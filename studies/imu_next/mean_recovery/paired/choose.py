"""Only development-side labels/features enter selection. Folds index excluded people."""
from fit_pairs import P,sys,np,pd,ProcessPoolExecutor
from robust import matrix,M,G,HIST,ROOT,estimator
from explain import dev,weights,score
sys.path.insert(0,str(M))
from design import layout

def init():
    global y,x,roles,extra,shift,folds
    h=pd.read_csv(G/'p1/history_roles.csv')
    x=np.concatenate([matrix(dev,ROOT/'dev.npz','dev'),matrix(h,HIST/'features.npz','hist')],axis=1)[1:]
    extra=len(dev)+np.flatnonzero(h.add_to_diagnostic)
    d=pd.concat([dev,h],ignore_index=True)
    assert len(extra)==763 and d.groupby('person').fold.nunique().max()==1
    y=d.class_id.to_numpy()
    folds=d.fold.to_numpy()
    shift=np.load(ROOT/'dev.npz')['shifts'][:,3]
    a=pd.read_csv(M/'roles.csv').query('direction==0')
    roles=pd.Index(dev.record).get_indexer(a[['A','B','C']].to_numpy().ravel()).reshape(3,194,3)
    for t in roles:
        np.testing.assert_array_equal(np.sort(t.ravel()),np.arange(len(dev)))
        assert not np.ptp(dev.person.to_numpy()[t],axis=1).any()
        assert not np.ptp(y[t],axis=1).any()

def fit(job):
    fold,m,seed=job
    out=np.full((2,2,len(dev),2),-1,np.int8)
    hist=extra[folds[extra]!=fold]
    for direction in range(2):
        for block in roles:
            rows=block[folds[block[:,0]]!=fold]
            train,a,b=layout(rows[:,[1,0,2]] if direction else rows)
            ix=np.r_[train,(hist[:,None]*3+np.arange(3)).ravel()]
            assert not np.isin(ix//3,b).any() and np.all(folds[ix//3]!=fold)
            assert not np.intersect1d(ix,(3*a[:,None]+[0,2]).ravel()).size
            q=x[m,a,::2]
            moved=q.copy()
            moved[...,66:118]=shift[a]
            clf=estimator('leaf5',seed).fit(x[m].reshape(-1,119)[ix],y[ix//3])
            out[direction][:,a]=clf.predict(np.stack([q,moved]).reshape(-1,119)).reshape(2,len(a),2)
    mask=dev.fold.to_numpy()!=fold
    assert out[:,:,mask].min()>=0 and out[:,:,~mask].max()==-1
    return out[:,:,mask]

def select():
    w=weights(dev,2718)
    choices=[]
    rows=[]
    methods=['rms','center']
    everyone=np.unique(dev.person)
    for f in range(5):
        d=dev[dev.fold!=f].reset_index(drop=True)
        z=np.load(P/f'inner{f}.npz')
        np.testing.assert_array_equal(z['record'],d.record)
        np.testing.assert_array_equal(z['seeds'],np.arange(101,121))
        a=score(d,z['pred'],w[:,np.isin(everyone,d.person)]).mean((2,3))
        chosen=a.argmax(axis=1)
        choices.append(chosen)
        for j,v in enumerate(['natural','shift']):
            rows.append([f,v,len(d),d.person.nunique(),*a[0,:,j],a[0,0,j]-a[0,1,j],
                         methods[chosen[0,j]],(chosen[1:,j]==0).mean()])
    pd.DataFrame(rows,columns='fold view recordings people rms center gap choice bootstrap_rms'.split()).to_csv(P/'choices.csv',index=False)
    np.savez_compressed(P/'routes.npz',chosen=choices,weights=w,people=everyone,methods=methods)

if __name__=='__main__':
    seeds=np.arange(101,121)
    if '--score' not in sys.argv:
        with ProcessPoolExecutor(8,initializer=init) as pool:
            for f in range(5):
                jobs=[(f,m,k) for m in range(2) for k in seeds]
                p=np.stack(list(pool.map(fit,jobs)))
                np.savez_compressed(P/f'inner{f}.npz',pred=p.reshape(2,len(seeds),*p.shape[1:]),
                                    seeds=seeds,record=dev.record[dev.fold!=f])
                print('excluded fold',f,flush=True)
    select()
