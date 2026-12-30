"""Post-hoc descriptive randomization diagnostic. The high/low gyro marker is observational.
Use only paired source-side close pairs with common support, preserving all high counts."""
from flow import *
def permute():
    p=build()
    C=['pair','full','third']
    p=p[p.close&p.high.notna()&(p.contrast=='I')]
    # Each pair instance occurs twice in the same order (two seeds) with same gyro label.
    keys=['ds','person','action']
    v=p[p.seed==seeds[0]].reset_index(drop=True)
    w=p[p.seed==seeds[1]].reset_index(drop=True)
    assert v[keys+['high']].equals(w[keys+['high']])
    rows=[];joint=[]
    rng=np.random.default_rng(77671)
    for ds,g in v.groupby('ds'):
        person=[]
        for pid,q in g.groupby('person'):
            values=[]
            for action,s in q.groupby('action'):
                high=s.high.to_numpy().astype(bool)
                n=int(high.sum())
                if n==0 or n==len(s):continue
                z=(s[C].values+w.loc[s.index,C].values)/2
                obs=z[high].mean(0)-z[~high].mean(0)
                mat=rng.random((2000,len(z)))
                ids=np.argpartition(mat,n-1,axis=1)[:,:n]
                total=z[ids].sum(1)
                expected=total/n-(z.sum(0)-total)/(len(s)-n)
                values.append(np.vstack([obs,expected]))
            if values:person.append(np.mean(values,0))
        b=np.mean(person,0)
        rows.append((ds,b,len(person)))
        if ds in main:joint.append(b)
    rows.append(('main',np.mean(joint,0),sum(n for ds,b,n in rows if ds in main)))
    ret=[]
    ref=pd.read_csv(OUT/'flow_summary.csv')
    for ds,b,n in rows:
        recorded=ref[(ref.scope=='high_minus_low_close')&(ref.ds==ds)&(ref.contrast=='I')][C].iloc[0]
        assert abs(recorded.values-b[0]).max()<1e-8
        for k,col in enumerate(C):
            ret.append(dict(ds=ds,n=n,metric=col,effect=b[0,k],null_low=np.quantile(b[1:,k],.025),null_high=np.quantile(b[1:,k],.975),
                            tail=(1+(abs(b[1:,k])>=abs(b[0,k])-1e-10).sum())/len(b)))
    t=pd.DataFrame(ret);t.to_csv(OUT/'gyro_permutation.csv',index=False)
    print(t.round(4).to_string(index=False))
if __name__=='__main__':permute()
