"""Joint bootstrap of fixed expansion, held-out people and acoustic source probes."""
from train import P,OLD,PHONE,meta,SEEDS,FINAL,np,pd
from bootstrap import draws,score_weighted
from sklearn.metrics import f1_score

d,t=meta('dev'),meta('locked')
people,w=draws(d)
w=w[:2001]
rows=[]
def report(name,v):
    lo,hi=np.percentile(v[1:],[2.5,97.5])
    rows.append(dict(name=name,value=v[0],lo=lo,hi=hi))
    return v


def read(path,table,seeds,key='pred'):
    with np.load(path) as z:
        np.testing.assert_array_equal(z['record'],table.record)
        np.testing.assert_array_equal(z['seeds'],seeds)
        return z[key]


def score(table,p):
    y=np.repeat(table.class_id.to_numpy(),p.shape[-1])
    pi=np.repeat(np.searchsorted(people,table.person),p.shape[-1])
    flat=p.reshape(-1,len(y))
    v=[]
    for start in range(0,len(flat),40):
        block=flat[start:start+40]
        f,_=score_weighted(y,pi,w,block)
        for k in [0,1]:
            ref=100*f1_score(y,block[0],labels=range(15),average='macro',zero_division=0,sample_weight=w[k,pi])
            np.testing.assert_allclose(f[k,0],ref)
        v.append(f)
    return np.concatenate(v,axis=1).reshape(len(w),*p.shape[:-2])


def votes(mid):
    pi=np.searchsorted(people,d.person)
    total=np.zeros((len(w),2,2,2))
    for c in range(15):
        idx=d.class_id.eq(c).to_numpy()
        weight=w[:,pi[idx]].astype(float)
        denom=weight.sum(1)
        total+=(weight@mid[...,idx].reshape(-1,idx.sum()).T/np.maximum(1,denom[:,None])).reshape(total.shape)
    # Fixed class denominator, missing classes contribute zero as in F1.
    return total/15


def delta(a):
    return (a[...,0,1]-a[...,0,0])-(a[...,1,1]-a[...,1,0])


def main():
    with np.load(OLD/'diagnostics'/'crossed_trees128.npz') as z:
        np.testing.assert_array_equal(z['seeds'],SEEDS)
        np.testing.assert_array_equal(z['cells'][2:],['BA','BB'])
        np.testing.assert_array_equal(z['levels'][[0,3]],[0,83])
        assert z['source_fields'][1]=='center'
        base=np.take(z['pred'][:,:,:,2:],[0,3],axis=4)
        center=np.take(z['sources'][:,2:,:,:,1],[0,3],axis=2)
    new=read(P/'diagnostic.npz',d,SEEDS)
    new_mid=100*read(P/'diagnostic.npz',d,SEEDS,'mid').mean(axis=(0,1))
    sy=[]
    tt=[]
    seed_rows=[]
    cells=[]
    for name,p,mid in [('base',base,center),('expanded',new,new_mid)]:
        f=score(d,p).mean(axis=1)
        per_seed=delta(f[0,:,0]-f[0,:,1])
        seed_rows.extend([dict(training=name,seed=k,S=v) for k,v in zip(SEEDS,per_seed)])
        u=f.mean(axis=1)
        a=votes(mid)
        s=report('S_'+name,delta(u[:,0]-u[:,1]))
        np.testing.assert_allclose(s[0],per_seed.mean())
        sy.append(s)
        tt.append(delta(a))
        for j,method in enumerate(['native','g']):
            report('T_'+name+'_'+method,tt[-1][:,j])
            for i,role in enumerate(['BA','BB']):
                for h,offset in enumerate([0,83]):
                    cells.append([name,method,role,offset,u[0,j,i,h],a[0,j,i,h]])
    np.testing.assert_allclose([sy[0][0],tt[0][0,0]-tt[0][0,1]],[8.408775834,3.411659534],atol=1e-7)
    pd.DataFrame(seed_rows).to_csv(P/'diagnostic_seeds.csv',index=False)
    pd.DataFrame(cells,columns='training method role position macro_f1 center_vote'.split()).to_csv(P/'cells.csv',index=False)
    o=read(PHONE/'outer.npz',t,FINAL)
    b=read(PHONE/'coverage.npz',t,FINAL)
    q=read(P/'outer.npz',t,FINAL)
    test=np.stack([o[0],o[1],q[0],b,q[1]])
    f=score(t,test)
    names=['base_native','base_g','expanded_native','expanded_g','permuted_g']
    pd.DataFrame(f[0].T,index=FINAL,columns=names).rename_axis('seed').to_csv(P/'held_seeds.csv')
    z=f.mean(axis=2)
    for i,key in enumerate(names): report(key,z[:,i])
    np.testing.assert_allclose(z[0,[0,1,3]],[17.83359769,18.26612566,22.73551163],atol=1e-6)
    hit=test==t.class_id.to_numpy()[:,None]
    by_user=[]
    for person,part in t.groupby('person'):
        by_user.append([person,len(part),*list(100*hit[:,:,part.index,:].mean((1,2,3)))])
    pd.DataFrame(by_user,columns=['person','records']+names).to_csv(P/'people.csv',index=False)
    report('held_gap_base',z[:,0]-z[:,1])
    report('held_gap_expanded',z[:,2]-z[:,3])
    report('held_gap_change',(z[:,2]-z[:,3])-(z[:,0]-z[:,1]))
    joint=np.column_stack([z[:,2]-z[:,0],z[:,3]-z[:,1],z[:,3]-z[:,4],sy[1]-sy[0],tt[1]-tt[0]])
    radius=np.quantile(np.abs(joint[1:]-joint[0]).max(axis=1),.95)
    for j,key in enumerate(['gain_native','gain_g','real_minus_permuted_g','change_S','change_T_native','change_T_g']):
        v=report(key,joint[:,j])
        rows[-1].update(sim_lo=v[0]-radius,sim_hi=v[0]+radius)
    result=pd.DataFrame(rows)
    result.to_csv(P/'results.csv',index=False)
    print(result.round(4).to_string(index=False))


if __name__=='__main__':
    main()
