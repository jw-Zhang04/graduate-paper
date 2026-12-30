"""Exploratory falsification. Defined after seeing the first fold's partial response.
Control uses *predicted* class of a third arm, never its true label. Other diagnostics use heldout outcomes.
"""
from readout import *
def shadow(z,sign,i,j,a,b):
    r=z.copy();pred=z.argmax(1)
    # Sort only the two nonwinners on the two indicated predictions
    s=sign*((pred==i).astype(int)-(pred==j).astype(int))
    change=(z[:,a]-z[:,b])*s<0
    r[change,a]=z[change,b];r[change,b]=z[change,a]
    assert np.array_equal(r.argmax(1),pred) and np.array_equal(np.sort(r),np.sort(z))
    return r
def calc():
    table=[];pool=[];decs=[];mp=[]
    for ds in FILES:
        for h in [1,2,3]:
            s=f'{ds}_{h}'
            if not (runs/(s+'.csv')).exists():continue
            meta=pd.read_csv(runs/(s+'.csv')).iloc[0].to_dict()
            if not meta['feasible']:continue
            i,j,a,b=[int(meta[n]) for n in 'ijab']
            d=np.load(runs/(s+'.npz'));y=d['y'];u=d['subject'];K=d['P6'].shape[1]
            code=np.zeros(K);code[i]=1;code[j]=-1
            for seed in seeds:
                fn=lambda q:runs/f'{s}_{seed}_{q}.npz'
                if not fn('Minus').exists():continue
                Z={q:np.load(fn(q))['logits'].astype(float) for q in ['Plus','Minus','P6','P3']}
                diff=(Z['Plus'][:,a]-Z['Plus'][:,b])-(Z['Minus'][:,a]-Z['Minus'][:,b])
                yhat=Z['P6'].argmax(1);truth=code[y];pred=code[yhat]
                # Mean log-odds forecast using P6 soft class scores and a two-row intervention.
                p=softmax(Z['P6'],axis=1)
                B=.1*(1-1/K)
                T=lambda a:(1-B)*np.eye(K)+B*d[a]
                # Linear transport of calibrated scores. Output may have negative coordinates, use only for rankings.
                delta=p@(np.linalg.inv(T('P6'))@(T('Plus')-T('Minus')))
                raw=softmax(Z['Plus'],axis=1)-softmax(Z['Minus'],axis=1)
                dc=delta[:,a]-delta[:,b];obs=raw[:,a]-raw[:,b]
                for v in np.unique(u):
                    k=u==v;yy=y[k];meta2=dict(ds=ds,h=h,person=v,seed=seed)
                    z,zp,zm=[Z[q][k] for q in ('P6','Plus','Minus')]
                    a0=shadow(z,1,i,j,a,b);b0=shadow(z,-1,i,j,a,b)
                    v1=difference(hscore(zp,yy,i,j,a,b),hscore(zm,yy,i,j,a,b))
                    v0=difference(hscore(a0,yy,i,j,a,b),hscore(b0,yy,i,j,a,b))
                    assert v0['ij_top1']==v0['ab_top1']==v0['true_auc']==0
                    # Decompose delta AUC over all cross-class pairs into same vs different reference label.
                    left=np.where(k&(y==i))[0];right=np.where(k&(y==j))[0]
                    def pair(z):
                        t=z[:,a]-z[:,b];return 50*(1+np.sign(t[left,None]-t[right]))
                    change=pair(Z['Plus'])-pair(Z['Minus'])
                    equal=yhat[left,None]==yhat[right]
                    correct=(yhat[left,None]==i)&(yhat[right]==j)
                    def margin(p):return p[k&(y==i)].mean()-p[k&(y==j)].mean()
                    record=dict(**meta2,H=v1['H'],auc=v1['auc'],true_auc=v1['true_auc'],swap_H=v0['H'],swap_auc=v0['auc'],
                        ij=v1['ij_top1'],same_part=(change*equal).mean(),different_part=(change*~equal).mean(),
                        same_fraction=equal.mean(),same_delta=change[equal].mean() if equal.any() else np.nan,
                        correct_part=(change*correct).mean(),other_part=(change*~correct).mean(),correct_share=correct.mean(),
                        orient_observed=margin(obs),orient_transport=margin(dc),
                        rms_observed=np.sqrt(np.mean(raw[k]**2)),rms_residual=np.sqrt(np.mean((raw[k]-delta[k])**2)))
                    assert abs(record['same_part']+record['different_part']-record['auc'])<1e-8
                    table.append(record)
                    # Logit response projection onto label code of the reference and the true label.
                    def coef(ref):
                        a=ref[k];b=diff[k]
                        return 0. if a.std()==0 else np.mean((a-a.mean())*b)/np.var(a)
                    for ref in ['P6','P3']:
                        pp=Z[ref].argmax(1);f=code[pp]
                        sets={'agree':(truth==f)&(f!=0),'predict_only':(truth==0)&(f!=0),
                              'truth_only':(truth!=0)&(f==0),'opposite':(truth*f<0),'all':np.ones(len(y),bool)}
                        for key,m in sets.items():
                            r=k&m
                            if not r.any():continue
                            sign=truth if key=='truth_only' else f
                            pool.append(dict(**meta2,ref=ref,subset=key,n=int(r.sum()),signed=(diff[r]*sign[r]).mean(),hit=np.mean(diff[r]*sign[r]>0)*100))
                        # Exact symmetric allocation of H to changes between vs within reference predicted classes:
                        # project d onto reference label indicators within this person, including class-specific means.
                        mu=np.bincount(pp[k],weights=diff[k],minlength=K)/np.maximum(1,np.bincount(pp[k],minlength=K))
                        fitted=mu[pp]
                        between=margin(fitted);within=margin(diff-fitted)
                        assert abs(between+within-record['H'])<1e-8
                        vpred=np.var(fitted[k]);vtotal=np.var(diff[k])
                        # Descriptive cross-fit: use the other validation persons in this fold to estimate a lookup.
                        # No ground-truth labels enter the lookup, and it is never used in model selection.
                        train=~k
                        den=np.bincount(pp[train],minlength=K)
                        num=np.bincount(pp[train],weights=diff[train],minlength=K)
                        pooled=np.divide(num,den,out=np.full(K,diff[train].mean()),where=den!=0)
                        cross=pooled[pp]
                        decs.append(dict(**meta2,ref=ref,H=record['H'],between=between,within=within,
                            cross_pred=margin(cross),cross_resid=margin(diff-cross),missing_rate=(den[pp[k]]==0).mean(),fraction_var=vpred/vtotal,sign_truth=coef(truth),sign_pred=coef(f)))
                        # Separate window-level true-role vs predicted-role conflict and per-person accuracy change
                        for yi,ki in [(i,'i'),(j,'j'),(a,'a'),(b,'b')]:
                            r=k&(y==yi)
                            q=(Z['Plus'][r].argmax(1)==yi).astype(float)-(Z['Minus'][r].argmax(1)==yi)
                            if ref=='P6':mp.append(dict(**meta2,role=ki,acc=q.mean()*100))
    return [pd.DataFrame(v) for v in (table,pool,decs,mp)]
def run():
    t,p,d,m=calc()
    for n,x in zip(['shadow','disagreement','readout_decomp','roles'],[t,p,d,m]):x.to_csv(OUT/(n+'.csv'),index=False)
    for n,x,extra in [('shadow',t,[]),('disagreement',p,['ref','subset']),('readout_decomp',d,['ref']),('roles',m,['role'])]:
        cols=[v for v in x.columns if v not in ['ds','h','seed','person']+extra]
        per=x.groupby(['ds','person']+extra,as_index=False)[cols].mean()
        ag=per.groupby(['ds']+extra)[cols].mean()
        joint=ag.reset_index().query("ds!='KU'")
        if extra:
            joint=joint.groupby(extra,as_index=False)[cols].mean()
        else:joint=joint[cols].mean().to_frame().T
        comb=pd.concat([ag.reset_index(),joint.assign(ds='main')])
        comb.to_csv(OUT/(n+'_mean.csv'),index=False)
        if n in ['shadow','readout_decomp']:print(comb.round(3).to_string(index=False))
    # Window counts within each person/seed are not independent observations.
    q=p.groupby(['ds','ref','subset']).agg(n_seed_windows=('n','sum'),persons=('person','nunique'),records=('seed','size'))
    q.to_csv(OUT/'disagreement_coverage.csv')
if __name__=='__main__':run()
