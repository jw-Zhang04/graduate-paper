"""Same queries and fitted models across familiar/unseen rotations, motion only."""
import mechanism as mech
from actions import P,ProcessPoolExecutor,np,pd
from explain import score,weights,together,COLUMNS

METHODS=['center','direction','rms']
N=12

def work(job):
    name,m,k=job
    d,features,r,sl,_,seeds=mech.data[name]
    x=features[m][...,:sl.start]
    f=d.fold.to_numpy()
    y=d.class_id.to_numpy()
    n=f.max()+1
    pred=np.full((n,2,len(d),2),-1,np.int8)
    for a,b,c in r.transpose(0,2,1):
        for fold in range(n):
            tr=c[f[c]!=fold]
            model=mech.prev.fit('leaf1',seeds[k],x[tr].reshape(-1,sl.start),y[tr].repeat(3))
            for side,ii in enumerate([a,b]):
                offset=(fold-f[ii])%n
                assert not np.isin(tr,ii).any()
                np.testing.assert_array_equal(np.isin(d.person.to_numpy()[ii],d.person.to_numpy()[tr]),offset!=0)
                pred[offset,side,ii]=model.predict(x[ii,::2].reshape(-1,sl.start)).reshape(-1,2)
    assert pred.min()>=0
    return pred

def summarize(name,p):
    d=mech.data[name][0]
    print(name,'training-missing classes by fold', [sorted(set(d.class_id)-set(d.class_id[d.fold!=i])) for i in sorted(d.fold.unique())],flush=True)
    w=weights(d if name=='phone' else d.drop(columns='fold'),2718 if name=='phone' else 14459)
    s=np.stack([score(d,a,w,d.class_id.nunique()).mean((1,3)) for a in p],axis=1)
    unseen=s[:,:,0]
    seen=s[:,:,1:].mean(2)
    rows=[[name,m,seen[0,j],unseen[0,j]] for j,m in enumerate(METHODS)]
    diffs={}
    for j,m in enumerate(METHODS[1:],1):
        a=seen[:,j]-seen[:,0]
        b=unseen[:,j]-unseen[:,0]
        diffs.update({m+'_seen':a,m+'_unseen':b,m+'_change':b-a})
    return rows,together(name,diffs)

if __name__=='__main__':
    mech.init()
    rows=[]
    tests=[]
    with ProcessPoolExecutor(8,initializer=mech.init) as pool:
        for name in ('phone','usc'):
            d,_,_,_,_,seeds=mech.data[name]
            p=np.stack([np.stack(list(pool.map(work,[(name,m,k) for k in range(N)]))) for m in METHODS])
            np.savez_compressed(P/f'rotation_{name}.npz',record=d.record,seeds=seeds[:N],pred=p,methods=METHODS)
            a,b=summarize(name,p)
            rows.extend(a)
            tests.extend(b)
            print(a,flush=True)
    pd.DataFrame(rows,columns=['dataset','method','seen','unseen']).to_csv(P/'rotation.csv',index=False)
    pd.DataFrame(tests,columns=COLUMNS).to_csv(P/'rotation_tests.csv',index=False)
