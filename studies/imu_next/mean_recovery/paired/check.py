"""Rebuild primary contrasts with sklearn and explicit decisions; refit seed 1 of each series."""
from fit_pairs import P,sys,np,pd
from verify import forest,macro,OUT,ROOT,M,G,HIST
from sklearn.metrics import f1_score
from mechanism import prev

def paired(ds):
    d=prev.d if ds=='phone' else prev.us
    truth=d.class_id.to_numpy()
    z=np.load(P/f'{ds}.npz')
    pred=z['pred']
    motion=z['motion']
    if ds=='phone':
        acc=np.load(OUT/'dev.npz')['acc']
        center,direction=acc
        context=prev.x[...,66:]
        shifted=np.concatenate([prev.shift,context[:,::2,-1:]],axis=-1)
        roles=pd.read_csv(M/'roles.csv').query('direction==0')
        r=np.stack([pd.Index(d.record).get_indexer(roles[c]) for c in 'ABC'],axis=1).reshape(3,-1,3)
    else:
        center=prev.ux[1,:,:,:32]
        direction=np.load(OUT/'usc.npz')['acc'][d.record]
        context=prev.ux[0,:,:,32:]
        shifted=prev.usshift
        rng=np.random.default_rng(14422)
        g=np.stack([rng.permutation(idx) for idx in d.groupby(['person','class_id']).indices.values()])
        r=np.stack([np.roll(g,j,axis=1) for j in range(3)])
    seed=int(z['seeds'][0])
    count=0
    for a,b,c in r.transpose(0,2,1):
        for m,x in [(0,center),(2,direction)]:
            model=forest(seed,5).fit(np.vstack(x[c]),truth[c].repeat(3))
            for j,ix in enumerate([a,b]):
                act=np.vstack(x[ix,::2])
                np.testing.assert_array_equal(model.predict(act),motion[j,0,m,ix].ravel())
                count+=len(act)
                for source,donor in enumerate([b,a] if j==0 else [a,b]):
                    sound=context[c].copy()
                    width=52 if ds=='phone' else sound.shape[-1]
                    sound[:,1,:width]=context[donor,1,:width]
                    mod=forest(seed,5).fit(np.c_[np.vstack(x[c]),np.vstack(sound)],truth[c].repeat(3))
                    for v,aux in enumerate([context[ix,::2],shifted[ix]]):
                        got=mod.predict(np.c_[act,np.vstack(aux)])
                        np.testing.assert_array_equal(got,pred[j,0,m,source,v,ix].ravel())
                        count+=len(got)
    levels=pd.read_csv(P/'levels.csv').query('dataset==@ds and leaf==5')
    changes=pd.read_csv(P/'changes.csv').query('dataset==@ds and leaf==5')
    for j,v in enumerate(['natural','shift']):
        for i,m in enumerate(z['methods']):
            ref=levels.query('view==@v and method==@m').iloc[0]
            recalculated=macro(d,pred[:,:,i,:,j]).mean((0,1))
            np.testing.assert_allclose(np.r_[macro(d,motion[:,:,i]).mean(),recalculated],
                                        [ref.motion,ref.other,ref.own],rtol=0,atol=1e-8)
        hits=motion==truth[:,None]
        state=(pred[:,:,0,:,j]==truth[:,None]).astype(int)
        for group in ('A','B'):
            use=(~hits[:,:,0]) & (hits[:,:,2]==(group=='A'))
            cm=np.bincount((2*state[:,:,0]+state[:,:,1])[use],minlength=4)
            row=changes.query('view==@v and group==@group').iloc[0]
            np.testing.assert_array_equal([cm.sum(),cm[2]+cm[3],cm[1],cm[2]],[row.n,row.base,row.gain,row.loss])
    print(ds,count,'first-seed decisions matched, all scores and switches matched',flush=True)

def choice():
    d=prev.d
    h=pd.read_csv(G/'p1/history_roles.csv')
    meta=pd.read_csv(ROOT/'manifest.csv').query("part=='dev'")
    qc=pd.read_csv(HIST/'qc.csv').query("qc=='ok'")
    np.testing.assert_array_equal(qc.record,h.record)
    keys=lambda a:set(zip(a.uid,a.bout))
    assert not keys(meta)&keys(qc[h.add_to_diagnostic.to_numpy()])
    data=np.load(HIST/'features.npz')
    hc=np.concatenate([data['natural'],np.broadcast_to(data['latitude'][:,None,None],(len(h),3,1))],axis=2)
    roles=pd.read_csv(M/'roles.csv').query('direction==0')
    a,c=[pd.Index(d.record).get_indexer(roles[key])[:194] for key in 'AC']
    ref=pd.read_csv(P/'choices.csv')
    out=np.load(P.parent/'outer1.npz')['pred'][:,1:3,1]
    t=pd.concat([prev.t,pd.read_csv(M/'transfer/tests.csv').query("status!='new_person'")],ignore_index=True)
    assert set(d.person)==set(t.person)
    routed=np.full((2,20,len(t),3),-1,np.int8)
    for f in range(5):
        z=np.load(P/f'inner{f}.npz')
        val=d[d.fold!=f]
        np.testing.assert_array_equal(z['record'],val.record)
        keep=d.fold.to_numpy()[a]!=f
        aa,cc=a[keep],c[keep]
        use=h.add_to_diagnostic.to_numpy() & (h.fold.to_numpy()!=f)
        assert not (set(h.person[use])|set(val.person)) & set(t.person[t.fold==f])
        train=np.stack([aa*3+1,cc*3,cc*3+1,cc*3+2],axis=1).ravel()
        for m,key in enumerate(['rms','center']):
            _,x,_,_,_=prev.design('phone',key,0)
            ha=data['acc'][:,2] if m==0 else np.load(OUT/'hist.npz')['acc'][0]
            X=np.vstack([x.reshape(-1,119)[train],np.vstack(np.concatenate([ha,hc],axis=2)[use])])
            y=np.r_[d.class_id.to_numpy()[train//3],h.class_id[use].to_numpy().repeat(3)]
            clf=forest(101,5).fit(X,y)
            for j in range(2):
                q=x[aa,::2].copy()
                if j:q[:,:,66:118]=prev.shift[aa]
                np.testing.assert_array_equal(clf.predict(np.vstack(q)),z['pred'][m,0,0,j,pd.Index(val.index).get_indexer(aa)].ravel())
        y=val.class_id.to_numpy().repeat(2)
        for j,v in enumerate(['natural','shift']):
            scores=[np.mean([100*f1_score(y,row,labels=range(15),average='macro',zero_division=0)
                             for row in pp[:,:,j].reshape(-1,len(y))]) for pp in z['pred']]
            line=ref.query('fold==@f and view==@v').iloc[0]
            np.testing.assert_allclose(scores,[line.rms,line.center],atol=1e-8,rtol=0)
            mask=t.fold.to_numpy()==f
            routed[j][:,mask]=out[:,np.argmax(scores)][:,mask]
    assert routed.min()>=0
    results=pd.read_csv(P/'outer.csv')
    for i,sl in enumerate([slice(0,512),slice(512,None)]):
        scores=macro(t.iloc[sl],routed[:,:,sl]).mean(1)
        np.testing.assert_allclose(scores,[results.natural[i],results['shift'][i]],rtol=0,atol=1e-8)
    print('5 fold first rotation refits, 10 inner choices and 2 outer batches matched')

if __name__=='__main__':
    prev.setup()
    paired('phone')
    paired('usc')
    choice()
