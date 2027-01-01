"""Test if overlap in nearest-centroid space means indistinguishability. Also follow a natural decision control."""
from common import *
from evaluate import hidden
from probes import features,auc
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
def fit(X,y,p):
    _,inv,counts=np.unique(np.c_[p,y],axis=0,return_inverse=True,return_counts=True)
    w=1/counts[inv.ravel()];w/=w.mean()
    ss=StandardScaler().fit(X,sample_weight=w)
    c=LogisticRegression(C=1.,solver='lbfgs',max_iter=600,tol=1e-6).fit(ss.transform(X),y,sample_weight=w)
    return lambda z:c.decision_function(ss.transform(z))
def bases(net):
    W=net.head.weight.numpy().astype(float)
    V=np.linalg.svd(W[1:]-W[0],full_matrices=True)[2]
    N=V[len(W)-1:].T
    assert np.max(abs((W[1:]-W[0])@N))<1e-7
    return V[:len(W)-1].T,N
def metric(z,y,k,a,b):
    cls=z.argmax(1)
    cm=np.bincount(y*k+cls,minlength=k*k).reshape(k,k)
    pairOK=np.array([(z[y==i,i]>z[y==i,j]).mean() for i,j in [(a,b),(b,a)]])
    full=np.diag(cm)/cm.sum(1)
    return dict(f1=200*(np.diag(cm)/(cm.sum(1)+cm.sum(0))).mean(),ba_all=100*full.mean(),
          binary=100*pairOK.mean(),all_pair=100*full[[a,b]].mean(),
          lost=100*(pairOK.mean()-full[[a,b]].mean()),other=100*np.delete(full,[a,b]).mean())
@torch.inference_mode()
def run(key):
    ds,h=key;k,t,u,X,Y,_=inputs(ds,h)
    names=LABELS[ds].split();w=names.index('walk');j=names.index('stairs' if ds=='WISDM' else 'down')
    a,b={'AICOS':('walk','down'),'MOT':('up','down'),'WISDM':('walk','stairs'),'KU':('walk','up')}[ds]
    A,B=names.index(a),names.index(b)
    trx=features(X.numpy().transpose(0,2,1).astype(float));tey=features(Y.numpy().transpose(0,2,1).astype(float))
    sr=[];reh=[];raw=[];preds={}
    for seed in SEEDS:
        for arm in ['P3','CE','P6']:
            net=model(k,stem(ds,h,seed,arm));U,N=bases(net)
            def table(t,x):
                H=hidden(net,x)
                walk=t.y.values==w;down=t.y.values==j
                hr=hidden(net,x[walk].flip(-1))
                z=torch.cat([hr,H[down]])
                pred=net.head(z).argmax(1).numpy()
                return H.numpy().astype(float),z.numpy().astype(float),np.r_[t.person.values[walk],t.person.values[down]],np.r_[np.zeros(walk.sum(),int),np.ones(down.sum(),int)],pred
            H,Z,p,y,pr=table(t,X)
            J,V,pv,yv,call=table(u,Y)
            rng=np.random.default_rng([7236,h,seed,DS.index(ds)])
            noise=y.copy()
            for pid in np.unique(p):
                v=p==pid;noise[v]=rng.permutation(y[v])
            diag=dict(ds=ds,h=h,seed=seed,arm=arm)
            for mode,P,label in [('full',np.eye(64),y),('row',U,y),('null',N,y),('permuted',np.eye(64),noise)]:
                f=fit(Z@P,label,p);z=f(V@P)
                preds[f'{seed}_{arm}_{mode}']=z
                for pid in np.unique(pv):
                    ix=pv==pid
                    l=ix&(yv==0);r=ix&(yv==1);g=l&(call==j);q=r&(call==j)
                    sr.append(dict(**diag,person=pid,space=mode,auc=100*auc(z[r],z[l]),ba=50*((z[r]>0).mean()+(z[l]<=0).mean()),
                        called_auc=100*auc(z[q],z[g]) if q.sum() and g.sum() else np.nan,
                        called_real_count=q.sum(),called_reversed_count=g.sum()))
            for mode,F,G in [('H',H,J),('HO',np.c_[H,trx],np.c_[J,tey]),('Habs',np.c_[H,abs(trx)],np.c_[J,abs(tey)])]:
                z=fit(F,t.y.values,t.person.values)(G)
                preds[f'{seed}_{arm}_multi_{mode}']=z
                for pid,g in u.groupby('person'):
                    s=metric(z[g.index],g.y.values,k,A,B)
                    raw.append(dict(**diag,person=pid,mode=mode,**s))
    # Class order for the origin probe: reversed walk, then natural descent (merged stairs in WISDM).
    np.savez_compressed(D/'separation_predictions'/f'{ds}_{h}.npz',**preds,person=pv,is_actual=yv,rows=u.row.values)
    print('readout',ds,h,flush=True)
    return sr,raw
if __name__=='__main__':
    (D/'separation_predictions').mkdir(exist_ok=True)
    z=parallel(run,[(d,h) for d in DS for h in FOLDS])
    sr=summarise(sum([x for x,_ in z],[]),['ds','arm','space'],'separation')
    raw=summarise(sum([x for _,x in z],[]),['ds','arm','mode'],'readout')
    w=raw.set_index(['mode','ds','arm','h','seed','person'])
    out=[]
    for x,y in [('HO','H'),('HO','Habs'),('Habs','H')]:
        r=w.loc[x]-w.loc[y];r['contrast']=x+'-'+y;out.append(r.reset_index())
    summarise(pd.concat(out,ignore_index=True),['ds','arm','contrast'],'readout_delta')
