"""Symmetric exact allocation of macro-F1 changes to disjoint decision groups."""
from fit_pairs import P,np,pd
from explain import G,dev
from analyze import predictions

def allocation(y,old,new,k,group):
    truth=np.bincount(y,minlength=k)
    def totals(p):
        return np.bincount(p[y==p],minlength=k),truth+np.bincount(p,minlength=k)
    t0,b0=totals(old)
    t1,b1=totals(new)
    assert b0.min()>0 and b1.min()>0
    u=.5*(1/b0+1/b1)
    v=.5*(t0+t1)/(b0*b1)
    # Per-decision changes in TP and predicted count, summed by motion group
    tp=(new==y)*u[new]-(old==y)*u[old]
    denom=v[old]-v[new]
    terms=np.stack([np.bincount(group,weights=a,minlength=4) for a in [tp,denom]])*200/k
    np.testing.assert_allclose(terms.sum(),200*(t1/b1-t0/b0).mean(),atol=1e-10)
    return terms

if __name__=='__main__':
    rows=[]
    ref=pd.read_csv(P/'levels.csv').query("leaf==5 and view=='shift'").set_index(['dataset','method'])
    for ds in ['phone','usc']:
        d=dev if ds=='phone' else pd.read_csv(G/'usc/files.csv').query("include==1 and part=='dev'").reset_index(drop=True)
        y=d.class_id.to_numpy().repeat(2)
        k=d.class_id.nunique()
        motion,pred,seeds=predictions(ds,5,d)
        tot=np.zeros((3,2,4))
        sizes=np.zeros(4,int)
        for j,s in np.ndindex(2,len(seeds)):
            center=motion[j,s,0].ravel()==y
            direction=motion[j,s,2].ravel()==y
            group=2*center+(~direction).astype(int)
            sizes+=np.bincount(group,minlength=4)
            for m in range(3):
                old,new=pred[j,s,m,:,1].reshape(2,-1)
                tot[m]+=allocation(y,old,new,k,group)
        tot/=2*len(seeds)
        D=tot.sum(1)
        np.testing.assert_allclose(D.sum(1),[ref.loc[(ds,m),'D'] for m in ('center','rms','direction')],atol=1e-9)
        for i,name in enumerate(['A','B','both_correct','center_only']):
            rows.append([ds,name,sizes[i],100*sizes[i]/sizes.sum(),*D[:,i],D[1,i]-D[0,i],D[2,i]-D[0,i],
                        *(tot[1,:,i]-tot[0,:,i])])
    frame=pd.DataFrame(rows,columns='dataset group n pct D_center D_rms D_direction H dir_minus_center H_tp H_denominator'.split())
    print(frame.round(3).to_string(index=False))
    frame.to_csv(P/'account.csv',index=False)
