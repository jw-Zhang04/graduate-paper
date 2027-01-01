"""Decompose observed low-band share on the actual 24-person MotionSense evaluation grid."""
from check import (V,D,R,torch,feat,auc,zipfile,pd,np,score,SEEDS,report)
from validation_20261229.collection_check import evaluation
def spectrum(x):
    z=x-x.mean(2,keepdims=True)
    return np.fft.rfft(z*np.hanning(100),axis=2)
def run():
    ev=evaluation('MOT')
    t=ev.query('y in (0,1)').reset_index(drop=True)
    g=np.zeros((len(t),3,100));u=np.zeros_like(g)
    with zipfile.ZipFile(V.parents[2]/'data/MotionSense_A_DeviceMotion.zip') as z:
        for (person,y,trial),s in t.groupby(['person','y','trial']):
            action=['dws','ups'][y]
            f=pd.read_csv(z.open(f'A_DeviceMotion_data/{action}_{trial}/sub_{person}.csv'))
            ids=s.start.to_numpy()[:,None]+np.arange(100)
            for name,x in [('gravity',g),('userAcceleration',u)]:
                x[s.index]=f[[name+'.'+j for j in 'xyz']].to_numpy()[ids].transpose(0,2,1)
    G,U=spectrum(g),spectrum(u)
    energy=lambda x: (abs(x)**2).sum(1)
    low=lambda v: v[:,1:4].sum(1)
    total=lambda v: v[:,1:].sum(1)
    den=total(energy(G+U))
    terms={'combined':low(energy(G+U))/den,'gravity_share':low(energy(G))/den,
           'linear_share':low(energy(U))/den,'cross_share':low(2*(G*U.conj()).real.sum(1))/den,
           'linear_only':low(energy(U))/total(energy(U)),'gravity_only':low(energy(G))/total(energy(G))}
    np.testing.assert_allclose(terms['combined'],sum(terms[k] for k in ['gravity_share','linear_share','cross_share']))
    np.testing.assert_allclose(terms['combined'],feat(torch.tensor(u+g),'MOT').numpy().ravel(),atol=1e-10)
    block=pd.DataFrame(terms)
    res=[]
    for p,s in t.groupby('person'):
        m=s.y.values==1
        for key in terms:
            v=block[key].values[s.index]
            res.append(dict(person=p,key=key,up=v[m].mean()*100,down=v[~m].mean()*100,auc=auc(v,m)))
    d=pd.DataFrame(res)
    d['delta']=d.up-d.down
    d.to_csv(R/'motion_person.csv',index=False)
    rows=[]
    w=np.random.default_rng(3001).multinomial(24,np.ones(24)/24,size=10000)/24
    for key,s in d.groupby('key'):
        lo,hi=np.quantile(w@s.delta.values,[.025,.975])
        rows.append(dict(key=key,up=s.up.mean(),down=s.down.mean(),delta=s.delta.mean(),lo=lo,hi=hi,
                         positive=(s.delta>0).sum(),auc=s.auc.mean()))
    out=pd.DataFrame(rows)
    ck=pd.read_csv(D/'natural.csv').query("ds=='MOT' and arm=='CE' and metric=='cue_auc'").iloc[0]
    np.testing.assert_allclose(out.query("key=='combined'").auc.iloc[0],ck['mean'],atol=.001)
    print(out.round(4).to_string(index=False))
    out.to_csv(D/'motion.csv',index=False)
    rows=[]
    for h in range(4):
        pick=ev.fold.eq(h)
        mask=ev.y[pick].isin([0,1]).values
        sub=t[t.fold==h]
        for seed in SEEDS:
            with np.load(V/f'runs/fixed/MOT_{h}_{seed}_1200_w1.npz') as f:
                for col in ('person','y'):np.testing.assert_array_equal(f[col][mask],sub[col])
                for arm in ('CE','Prior3','Prior6'):
                    for key in ('combined','gravity_only','linear_only'):
                        for row in score('MOT','up_down',sub,terms[key][sub.index],f[arm][mask].astype(float),
                                         f['CE'][mask],1,0,arm):
                            rows.append(dict(tag=key,seed=seed,fold=h,**row))
    report(rows,'components')
    # The raw reconstruction and the normalized model inputs must yield the same diagnostic.
    src=pd.read_csv(D/'natural.csv').query("tag=='fixed' and ds=='MOT' and arm in ('CE','Prior3','Prior6')")
    rec=pd.read_csv(D/'components.csv').query("tag=='combined' and arm in ('CE','Prior3','Prior6')")
    z=src.merge(rec,on=['arm','metric'],validate='1:1')
    np.testing.assert_allclose(z.mean_x,z.mean_y,atol=.001)
if __name__=='__main__':run()
