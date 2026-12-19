"""Independent first-seed replay from named recording roles and P0 fold masks."""
from train import P,OLD,H,PHONE,PRIVATE,BASE,meta,np,pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.utils.class_weight import compute_sample_weight


def raw(path,d):
    with np.load(path) as z:
        np.testing.assert_array_equal(z['record'],d.record)
        return [np.concatenate((z['acc'][:,i],z['natural'],
                                np.tile(z['latitude'][:,None,None],(1,3,1))),axis=2)
                for i in range(2)]


def check():
    d,t=meta('dev'),meta('locked')
    h=pd.read_csv(P/'history_roles.csv')
    x=raw(PRIVATE/'dev.npz',d)
    hx=raw(H/'features.npz',h)
    tx=raw(PRIVATE/'locked.npz',t)
    idx=pd.Index(d.record)
    y=d.class_id.to_numpy()
    eligible=h.add_to_diagnostic.to_numpy()
    with np.load(PRIVATE/'dev.npz') as z:
        sound=z['shifts']
    with np.load(P/'diagnostic.npz') as z:
        pred,mid=z['pred'],z['mid']
    params=dict(n_estimators=128,criterion='entropy',class_weight='balanced',n_jobs=1)
    n=0
    for (direction,r),tab in pd.read_csv(OLD/'roles.csv').groupby(['direction','round']):
        a,b,c=[idx.get_indexer(tab[k]) for k in 'ABC']
        i=(r+direction)%2
        assert np.array_equal(y[a],y[b]) and np.array_equal(d.person.to_numpy()[a],d.person.to_numpy()[b])
        train=np.concatenate([np.concatenate([x[i][a,1:2],x[i][c]],axis=1).reshape(-1,119),
                              hx[i][eligible].reshape(-1,119)])
        labels=np.r_[np.repeat(y[a],4),np.repeat(h.class_id.to_numpy()[eligible],3)]
        model=ExtraTreesClassifier(random_state=101,**params).fit(train,labels)
        leaves=model.apply(train)
        wt=compute_sample_weight('balanced',labels)
        for j,donor in enumerate([a,b]):
            for l,pos in enumerate([0,3]):
                query=x[i][b][:,[0,2]].copy()
                query[:,:,66:118]=sound[donor,pos]
                np.testing.assert_array_equal(model.predict(query.reshape(-1,119)).reshape(-1,2),
                                              pred[direction,0,i,j,l,b])
                # Reconstruct the weighted share directly for a target in each cell.
                one=model.apply(query[0])
                den=np.array([((leaves==v)*wt[:,None]).sum(0) for v in one])
                share=((one==leaves[0])*wt[0]/den).mean()
                np.testing.assert_allclose(share,mid[direction,0,i,j,l,b[0]],atol=1e-12)
                n+=query.shape[0]*2
    plan=pd.read_csv(PHONE/'coverage_roles.csv')
    with np.load(P/'outer.npz') as z:
        o=z['pred']
    for f in [1,4]:
        masks=plan[plan.part!='locked']['o'+str(f)].eq('train').to_numpy()
        take=t.fold.eq(f).to_numpy()
        for i in [0,1]:
            tr=np.concatenate([x[i],hx[i]])[masks]
            labels=np.r_[y,h.class_id.to_numpy()][masks]
            who=np.r_[d.person.to_numpy(),h.person.to_numpy()][masks]
            assert set(who).isdisjoint(t.person[take])
            if i:
                rng=np.random.default_rng(73501)
                for u in sorted(set(who)):
                    sub=who==u
                    before=labels[sub]
                    labels[sub]=rng.permutation(before)
                    np.testing.assert_array_equal(np.sort(labels[sub]),np.sort(before))
            m=ExtraTreesClassifier(random_state=1101,**params).fit(tr.reshape(-1,119),np.repeat(labels,3))
            np.testing.assert_array_equal(m.predict(tx[i][take].reshape(-1,119)),o[i,0,take].ravel())
            n+=3*take.sum()
    print('Verified',n,'decisions and 24 weighted source shares')


if __name__=='__main__':
    check()
