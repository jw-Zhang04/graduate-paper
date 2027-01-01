"""Compare artificial source decoding with readout on natural examples. Frozen P3, no test fitting."""
from separate import *
def test(f,train_y,eval_y,z,call,pt,pv,target,frame,base):
    score=f(z)
    for pid in np.unique(pv):
        ix=pv==pid;l=ix&(eval_y==0);r=ix&(eval_y==1)
        g=l&(call==target);q=r&(call==target)
        frame.append(dict(**base,person=pid,auc=100*auc(score[r],score[l]),ba=50*((score[r]>0).mean()+(score[l]<=0).mean()),
                         called_auc=100*auc(score[q],score[g]) if q.sum() and g.sum() else np.nan,
                         min3_auc=100*auc(score[q],score[g]) if min(q.sum(),g.sum())>=3 else np.nan,
                         error_N=g.sum(),hit_N=q.sum()))
@torch.inference_mode()
def run_nat(key):
    ds,h=key;k,t,u,X,Y,_=inputs(ds,h)
    names=LABELS[ds].split()
    pairs=[('walk','stairs')] if ds=='WISDM' else [('walk','down'),('up','down'),('walk','up')]
    rows=[]; saved={}
    for seed in SEEDS:
        net=model(k,stem(ds,h,seed,'P3'));U,N=bases(net)
        def f(t,x):
            hh=hidden(net,x)
            w=t.y.values==names.index('walk')
            b=hh.clone();b[w]=hidden(net,x[w].flip(-1))
            return [(a.numpy().astype(float),net.head(a).argmax(1).numpy()) for a in (hh,b)]
        train=f(t,X);ev=f(u,Y)
        for task,items in enumerate((pairs,pairs[:1])):
            for act,opp in items:
                idx,tar=names.index(act),names.index(opp)
                e=u.y.isin([idx,tar]).values;tr=t.y.isin([idx,tar]).values
                y=(t.y.values[tr]==tar).astype(int);yv=(u.y.values[e]==tar).astype(int)
                p=t.person.values[tr];pv=u.person.values[e]
                Z=train[task][0][tr];V=ev[task][0][e];call=ev[task][1][e]
                # Deterministic stacking puts walk first, as in separate.py. Avoid solver
                # sensitivity when the same two samples are almost tied.
                if task:
                    it=np.argsort(y,kind='stable');iv=np.argsort(yv,kind='stable')
                    Z,p,y=Z[it],p[it],y[it];V,pv,yv,call=V[iv],pv[iv],yv[iv],call[iv]
                prefix=f'{seed}_{act}_{opp}_{task}'
                saved[prefix+'_y']=yv;saved[prefix+'_p']=pv;saved[prefix+'_pred']=call
                base=dict(ds=ds,h=h,seed=seed,pair=act+'-'+opp,task=['natural','reverse'][task])
                rng=np.random.default_rng([6045,h,seed,DS.index(ds)])
                for mode,P in [('full',np.eye(64)),('row',U),('orthogonal',N)]:
                    func=fit(Z@P,y,p)
                    saved[prefix+'_'+mode]=func(V@P)
                    test(func,y,yv,V@P,call,p,pv,tar,rows,dict(**base,space=mode,repeat=0))
                if idx==names.index('walk') and opp in ('stairs','down'):
                    for it in range(12):
                        rr=np.linalg.qr(rng.standard_normal((64,k-1)))[0]
                        perm=y.copy()
                        for pid in np.unique(p):perm[p==pid]=rng.permutation(y[p==pid])
                        for mode,P,lab in [('random_kminus1',rr,y),('permutation',np.eye(64),perm)]:
                            test(fit(Z@P,lab,p),lab,yv,V@P,call,p,pv,tar,rows,dict(**base,space=mode,repeat=it))
    np.savez_compressed(D/'separation_predictions'/f'natural_{ds}_{h}.npz',**saved)
    print(ds,h,flush=True)
    return rows
if __name__=='__main__':
    rows=sum(parallel(run_nat,[(ds,h) for ds in DS for h in FOLDS]),[])
    z=pd.DataFrame(rows);z.to_csv(D/'extra_all.csv.gz',index=False,float_format='%.9g')
    fields=['ds','pair','task','space','h','seed','person']
    z=z.drop(columns='repeat').groupby(fields).mean().reset_index()
    summarise(z,['ds','pair','task','space'],'extra')
    t=z.set_index(['space','task','ds','pair','h','seed','person'])
    terms=[]
    for a,b in [('orthogonal','row'),('full','row'),('row','random_kminus1')]:
        df=t.loc[a]-t.loc[b]
        df=df.dropna(subset=['auc']).reset_index();df['contrast']=a+'-'+b;terms.append(df)
    summarise(pd.concat(terms,ignore_index=True).drop(columns=['error_N','hit_N']),['ds','pair','task','contrast'],'extra_delta')
