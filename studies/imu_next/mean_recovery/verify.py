"""Independent index/score path for the P0 contrast and P1 expanded fold fits."""
from actions import P,G,M,HIST,ROOT,OUT,np,pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

def forest(seed,leaf=1):
    return ExtraTreesClassifier(n_estimators=128,criterion='entropy',class_weight='balanced',
                                random_state=seed,min_samples_leaf=leaf,max_features='sqrt',n_jobs=1)

def macro(table,p):
    y=table.class_id.to_numpy().repeat(p.shape[-1])
    out=[100*f1_score(y,q,labels=np.arange(table.class_id.nunique()),average='macro',zero_division=0)
         for q in p.reshape(-1,len(y))]
    return np.asarray(out).reshape(p.shape[:-2])

def primary():
    from mechanism import prev
    prev.setup()
    ref=pd.read_csv(P/'mechanism.csv').query("view=='shift'").set_index(['dataset','method'])
    for name in ['phone','usc']:
        mobile=name=='phone'
        table=prev.d if mobile else prev.us
        labels=table.class_id.to_numpy()
        if mobile:
            block=np.load(OUT/'dev.npz')['acc'][1]
            s=np.load(ROOT/'dev.npz')
            ctx=np.concatenate([s['natural'],np.broadcast_to(s['latitude'][:,None,None],(len(table),3,1))],axis=2)
            moved=np.concatenate([s['shifts'][:,3],ctx[:,::2,-1:]],axis=2)
            roles=pd.read_csv(M/'roles.csv').query("direction==0")
            plan=np.stack([pd.Index(table.record).get_indexer(roles[c]) for c in 'ABC'],axis=1).reshape(3,-1,3)
        else:
            block=np.load(OUT/'usc.npz')['acc'][table.record]
            ctx=prev.ux[0,:,:,32:]
            moved=prev.usshift
            rng=np.random.default_rng(14422)
            g=np.stack([rng.permutation(idx) for idx in table.groupby(['person','class_id']).indices.values()])
            plan=np.stack([np.roll(g,j,axis=1) for j in range(3)])
        z=np.load(P/f'{name}.npz')
        pred=z['pred']
        n=0
        for r in plan:
            a,b,c=r.T
            for j in [0,1]:
                sound=ctx[c].copy()
                sound[:,1,:moved.shape[-1]-int(mobile)]=ctx[r[:,j],1,:moved.shape[-1]-int(mobile)]
                x=np.concatenate([block[c],sound],axis=-1).reshape(3*len(c),-1)
                model=forest(int(z['seeds'][0])).fit(x,labels[c].repeat(3))
                for side,ii in enumerate([a,b]):
                    for h,part in enumerate([ctx[ii][:,::2],moved[ii]]):
                        t=np.concatenate([block[ii][:,::2],part],axis=-1).reshape(2*len(c),-1)
                        got=model.predict(t).reshape(-1,2)
                        np.testing.assert_array_equal(got,pred[side,0,3,int(j==side),h,ii])
                        n+=got.size
        for i,m in enumerate(z['methods']):
            score=macro(table,pred[:,:,i,:,1]).mean((0,1))
            mot=macro(table,z['motion'][:,:,i]).mean()
            np.testing.assert_allclose(np.r_[mot,score],ref.loc[(name,m),['motion','other','own']].to_numpy(float),rtol=0,atol=1e-8)
        print('P0',name,n,'first-seed direction decisions matched; all-seed F1 matched',flush=True)

def expanded():
    d=pd.read_csv(ROOT/'manifest.csv')
    h=pd.read_csv(HIST/'qc.csv').query("qc=='ok'")
    t=pd.read_csv(ROOT/'transfer/qc.csv').query("qc=='ok'")
    src=pd.concat([d[d.part=='dev'],h],ignore_index=True)
    val=pd.concat([d[d.part=='locked'],t[t.status!='new_person']],ignore_index=True)
    assert not pd.concat([src,val]).duplicated(['uid','timestamp']).any()
    def matrix(path):
        z=np.load(path)
        return np.dstack([z['acc'][:,1],z['natural'],np.tile(z['latitude'][:,None,None],(1,3,1))])
    x=np.vstack([matrix(ROOT/'dev.npz'),matrix(HIST/'features.npz')])
    q=np.vstack([matrix(ROOT/'locked.npz'),matrix(ROOT/'transfer/natural.npz')[t.status!='new_person']])
    z=np.load(P/'outer1.npz')
    np.testing.assert_array_equal(z['record'],val.record)
    p=z['pred'][:,0]
    for fold in range(5):
        a=src.fold!=fold
        b=val.fold==fold
        assert set(src.uid[a]).isdisjoint(val.uid[b])
        train=x[a].reshape(-1,119)
        test=q[b].reshape(-1,119)
        y=src.class_id[a].to_numpy().repeat(3)
        model=forest(1101,5).fit(train[:,:66],y)
        scaler=StandardScaler().fit(train[:,66:])
        aux=LogisticRegression(class_weight='balanced',C=.1,max_iter=3000).fit(scaler.transform(train[:,66:]),y)
        np.testing.assert_array_equal(aux.classes_,model.classes_)
        pred=aux.classes_[np.argmax(model.predict_proba(test[:,:66])+aux.predict_proba(scaler.transform(test[:,66:])),axis=1)]
        np.testing.assert_array_equal(pred,p[0,2,b].ravel())
    ref=pd.read_csv(P/'held.csv').query("expanded==1 and method=='base'").set_index(['batch','model'])
    for batch,sl in [('main',slice(0,512)),('second',slice(512,None))]:
        for i,m in enumerate(z['arms']):
            score=macro(val.iloc[sl],p[:,i,sl]).mean()
            np.testing.assert_allclose(score,ref.loc[(batch,m),'macro_f1'],rtol=0,atol=1e-8)
    print('P1 2772 first-seed expanded split decisions matched across folds; two-batch g F1 matched')

if __name__=='__main__':
    primary()
    expanded()
