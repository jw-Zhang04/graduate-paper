"""Conservative lower bounds for the explanation 'one temperature + one bias per class'.
Within each person and truth stratum, all 2..K-way cycles constrain top-1 changes.
For each pair of wrong classes, sorted input logit gaps must admit a threshold.
"""
from readout import *
import itertools
from functools import lru_cache
@lru_cache(None)
def orders(k):
    p=np.array(list(itertools.permutations(range(k))))
    return (p[:,:,None]>p[:,None,:]).reshape(len(p),-1).astype(float)
def certify(z,w,y):
    k=z.shape[1];pred1=z.argmax(1);pred2=w.argmax(1)
    a=np.sort(z,axis=1);b=np.sort(w,axis=1)
    ok=(a[:,-1]>a[:,-2])&(b[:,-1]>b[:,-2])
    A=B=C=E=F=G=H=0
    for c in range(k):
        g=(y==c)&ok
        M=np.bincount(k*pred1[g]+pred2[g],minlength=k*k).reshape(k,k)
        A+=np.triu(np.minimum(M,M.T),1).sum()
        B+=(orders(k)@M.ravel()).min()
        u=np.arange(k);p,q=np.triu_indices(k-1,1);p,q=u[u!=c][p],u[u!=c][q]
        X=z[y==c];Y=w[y==c]
        x=X[:,p]-X[:,q];t=Y[:,p]-Y[:,q]
        # Ignore tied target comparisons, then allow independent ordering inside tied source blocks. This only relaxes the null.
        g=np.argsort(x,axis=0,kind='stable')
        s=np.take_along_axis(np.sign(t),g,axis=0)
        loss=(s<0).sum(0)+np.minimum(0,s.cumsum(0).min(0))
        C+=loss.sum()
        F+=np.minimum(((x>0)&(t<0)).sum(0),((x<0)&(t>0)).sum(0)).sum()
        H+=((x*t)<0).sum()
        E+=x.size;G+=(t==0).sum()+(np.diff(np.sort(x,axis=0),axis=0)==0).sum()
    assert A<=B and F<=C and (C<=H or G)
    return dict(reversal=100*A/len(y),cycle=100*B/len(y),changed=100*(pred1!=pred2).mean(),
       wrong_pair_reversal=100*F/E,wrong_pair_threshold=100*C/E,wrong_pair_changed=100*H/E,
       top_ties=len(y)-int(ok.sum()),order_ties=G)
def run():
    rows=[]
    for ds in FILES:
        for h in (1,2,3):
            tag=f'{ds}_{h}'
            if not (runs/f'{tag}_{seeds[-1]}_M6.npz').exists():continue
            p=np.load(runs/(tag+'.npz'));y=p['y'];s=p['subject']
            Z={(arm,seed):np.load(runs/f'{tag}_{seed}_{arm}.npz')['logits'].astype(float) for arm in ('Plus','Minus','P6','P3','M6','M3') for seed in seeds}
            for pid in np.unique(s):
                ix=s==pid
                for src,dst in [('Minus','Plus'),('P3','P6'),('M3','M6'),('P6','M6'),('P3','M3')]:
                    for seed in seeds:
                        r=certify(Z[src,seed][ix],Z[dst,seed][ix],y[ix])
                        rows.append(dict(ds=ds,h=h,person=pid,contrast=src+'_to_'+dst,seed=seed,**r))
                for arm in ['P6','P3','M6','M3','Plus','Minus']:
                    r=certify(Z[arm,seeds[0]][ix],Z[arm,seeds[1]][ix],y[ix])
                    rows.append(dict(ds=ds,h=h,person=pid,contrast='seeds_'+arm,seed=0,**r))
    a=pd.DataFrame(rows);a.to_csv(OUT/'certificates.csv',index=False)
    b=a.groupby(['ds','contrast'],as_index=False)[list(a.columns[5:])].mean()
    avg=b[b.ds.isin(main)].groupby('contrast',as_index=False)[list(a.columns[5:])].mean().assign(ds='main')
    pd.concat([b,avg]).to_csv(OUT/'certificates_mean.csv',index=False)
    print(avg.round(3).to_string(index=False))
if __name__=='__main__':run()
