import actions as af
from actions import P,ROOT,OUT,G,sys,np,pd,ProcessPoolExecutor
sys.path.insert(0,str(P))
import mechanism as mech

def phone(row):
    person,ts,platform,directions=row
    a=np.loadtxt(ROOT/'raw'/f'{person:02}_{int(ts)}_acc.dat')
    x=np.stack([af.window(a,i) for i in range(3)])/(9.80665 if platform=='android' else 1.)
    block=x-x.mean(axis=1,keepdims=True)+directions[:,:,None,:]
    return np.array([[af.feature(pd.DataFrame(t,columns=list('XYZ')),0,80).to_numpy()[0]
                       for t in part] for part in block],np.float32)

def prepare():
    sys.path.insert(0,str(G/'usc'))
    from prepare_usc import original,features
    _,values,_=original()
    mech.init()
    for ds,(d,feat,roles,sl,_,seeds) in mech.data.items():
        rng=np.random.default_rng(145917)
        index=np.empty((4,len(d)),int)
        for ix in index:
            for col in roles[0].T:
                while True:
                    a=rng.permutation(col)
                    if np.all(a!=col):break
                ix[col]=a
            for r in roles:
                for col in r.T:np.testing.assert_array_equal(np.sort(ix[col]),np.sort(col))
        mu=feat['base'][...,:3].astype(float)
        directions=mu/np.linalg.norm(mu,axis=2,keepdims=True)
        dirs=directions[index]
        if ds=='phone':
            meta=pd.read_csv(ROOT/'manifest.csv').query("part=='dev' and qc=='ok'").set_index('record').loc[d.record]
            args=[(r.person,r.timestamp,r.platform,dirs[:,j]) for j,r in enumerate(meta.itertuples())]
            with ProcessPoolExecutor(6,initializer=af.init) as pool:
                z=np.stack(list(pool.map(phone,args,chunksize=4)),axis=1)
        else:
            x=values[d.record,:,:3].reshape(len(d),3,200,3)
            z=features((x-x.mean(axis=2,keepdims=True))[None]+dirs[:,:,:,None,:])
        np.testing.assert_allclose(z[...,:3],dirs,atol=2e-6)
        np.testing.assert_allclose(z[...,3:6] if ds=='phone' else z[...,4:7],
            np.broadcast_to(feat['center'][...,3:6] if ds=='phone' else feat['center'][...,4:7],dirs.shape),atol=2e-6)
        np.savez_compressed(OUT/f'sham_{ds}.npz',features=z,index=index)
        print(ds,z.shape,flush=True)

def init():
    mech.init()
    for ds,(_,f,_,sl,_,_) in mech.data.items():
        for i,v in enumerate(np.load(OUT/f'sham_{ds}.npz')['features']):
            f[i]=f['center'].copy()
            f[i][...,:sl.start]=v

if __name__=='__main__':
    if '--use-prepared' in sys.argv:
        mech.init()
    else:
        prepare()
    with ProcessPoolExecutor(6,initializer=init) as pool:
        for ds,(d,_,_,_,_,seeds) in mech.data.items():
            jobs=[(ds,j%4,j) for j in range(len(seeds))]
            results=list(pool.map(mech.work,jobs))
            pred,motion=[np.stack([x[i] for x in results],axis=1) for i in (1,2)]
            np.savez_compressed(P/f'sham_{ds}.npz',record=d.record,seeds=seeds,pred=pred,motion=motion)
            print(ds,pred.shape,flush=True)
