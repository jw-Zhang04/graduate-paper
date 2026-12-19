"""Fixed paired tests on phone. No outer-label model choice."""
from actions import P,M,G,CACHE,ROOT,OUT,HIST,sys,np,pd,ProcessPoolExecutor
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,str(G))
from models import estimator

ARMS=['leaf1','leaf5','split','motion','context']
METHODS=['base','rms','center']
N=20
def tables():
    df=pd.read_csv(M/'records.csv')
    r=pd.read_csv(M/'transfer/tests.csv')
    return [df.query('part==@part').reset_index(drop=True) for part in ['dev','locked']]+[pd.read_csv(G/'p1/history_roles.csv'),r]

def matrix(df,path,key):
    z=np.load(path)
    center=np.load(OUT/f'{key}.npz')
    for src in (z,center): np.testing.assert_array_equal(src['record'],df.record)
    x=np.empty((3,len(df),3,119),np.float32)
    x[:2,:,:,:66]=z['acc'][:,1:].swapaxes(0,1)
    x[2,:,:,:66]=center['acc'][0]
    x[:,:,:,66:118]=z['natural']
    x[:,:,:,118]=z['latitude'][:,None]
    assert np.isfinite(x).all()
    return x

def init():
    global d,t,x,z,roles,shift,trainsets,label,folds,tags
    dev,test,hist,tr=tables()
    d=pd.concat([dev,hist],ignore_index=True)
    x=np.concatenate([matrix(dev,ROOT/'dev.npz','dev'),matrix(hist,HIST/'features.npz','hist')],axis=1)
    use=tr.status!='new_person'
    t=pd.concat([test,tr[use]],ignore_index=True)
    z=np.concatenate([matrix(test,ROOT/'locked.npz','locked'),matrix(tr,ROOT/'transfer/natural.npz','transfer')[:,use]],axis=1)
    assert len(t)==924 and len(d)==1514 and t.groupby('person').fold.nunique().max()==1
    label=d.class_id.to_numpy()
    shift=np.load(ROOT/'dev.npz')['shifts'][:,3]
    roles=pd.Index(dev.record).get_indexer(pd.read_csv(M/'roles.csv').query('direction==0')[['A','B','C']].to_numpy().ravel()).reshape(3,194,3)
    trainsets=[np.arange(582),np.r_[np.arange(582),582+np.flatnonzero(hist.add_to_diagnostic)]]
    assert len(trainsets[1])==1345
    cap=np.load(G/'capacity/predictions.npz')
    np.testing.assert_array_equal(cap['record'],dev.record)
    folds=[cap['folds'][:N]]
    tags=[cap['tags'][:N,1]]
    rng=np.random.default_rng(14621)
    ids=trainsets[1]
    bins=np.stack([np.stack([rng.permutation(3*len(ids))%3,np.repeat(rng.permutation(len(ids))%3,3)]) for _ in range(N)])
    folds.append(bins)
    shuffled=np.tile(label[ids],(N,1))
    for ii in d.iloc[ids].groupby('person').indices.values():
        for j in range(N):shuffled[j,ii]=rng.permutation(label[ids][ii])
    tags.append(shuffled)

def linear(x,y,q):
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=3000)).fit(x,y)
    return m.predict_proba(q)

def predict(tr,y,q,seed):
    # First dimension = method. Same class order and same auxiliary classifier for every arm.
    assert np.all(tr[...,66:]==tr[0,:,66:]) and np.all(q[...,66:]==q[0,:,66:])
    classes=np.unique(y)
    aux=linear(tr[0,:,66:],y,q[0,:,66:])
    out=[]
    for a,b in zip(tr,q):
        both=[estimator(name,seed).fit(a,y).predict(b) for name in ARMS[:2]]
        mot=estimator('leaf5',seed).fit(a[:,:66],y).predict_proba(b[:,:66])
        out.append([*both,classes[(mot+aux).argmax(1)],classes[mot.argmax(1)],classes[aux.argmax(1)]])
    return np.array(out,np.int8)

def outer(job):
    ext,k=job
    mask=(np.arange(len(d))<582) | bool(ext)
    out=np.full((3,5,len(t),3),-1,np.int8)
    for fold in range(5):
        a=mask&(d.fold.to_numpy()!=fold)
        b=t.fold.to_numpy()==fold
        assert not set(d.person[a])&set(t.person[b])
        q=z[:,b].reshape(3,-1,119)
        out[:,:,b]=predict(x[:,a].reshape(3,-1,119),label[a].repeat(3),q,1101+k).reshape(3,5,-1,3)
    assert out.min()>=0
    return out

def diag(job):
    ext,k=job
    extra=trainsets[ext][582:]
    out=np.full((3,5,2,2,2,582,2),-1,np.int8)
    for a,b,c in roles.transpose(0,2,1):
        ix=np.stack([a,b])
        tr=np.r_[c,extra]
        assert not np.intersect1d(tr,ix.ravel()).size
        np.testing.assert_array_equal(label[c],label[a])
        np.testing.assert_array_equal(label[c],label[b])
        src=x[:,tr].copy()
        target=x[:,ix][:,:,:,::2]
        moved=target.copy()
        moved[...,66:118]=shift[ix]
        q=np.stack([target,moved],axis=1).reshape(3,-1,119)
        for j,donor in enumerate(ix):
            src[:,:len(c),1,66:118]=x[:,donor,1,66:118]
            p=predict(src.reshape(3,-1,119),label[tr].repeat(3),q,101+k).reshape(3,5,2,2,len(c),2)
            for side,rows in enumerate(ix):
                out[:,:,side,int(j==side)][:,:,:,rows]=p[:,:,:,side]
    assert out.min()>=0
    np.testing.assert_array_equal(out[:,3,:,0],out[:,3,:,1])
    np.testing.assert_array_equal(out[0,4],out[2,4])
    return out

def pseudo(job):
    ext,k=job
    ix=trainsets[ext]
    a=x[:1,ix].reshape(1,-1,119)
    y=tags[ext][k].repeat(3)
    out=np.full((5,2,len(y)),-1,np.int8)
    for mode in [0,1]:
        for fold in range(3):
            b=folds[ext][k,mode]==fold
            if mode==1:assert np.all(b.reshape(-1,3)==b[::3,None])
            out[:,mode,b]=predict(a[:,~b],y[~b],a[:,b],5101+k)[0]
    assert out.min()>=0
    return out

if __name__=='__main__':
    init()
    with ProcessPoolExecutor(8,initializer=init) as pool:
        for stage in ['diag','outer','pseudo']:
            if len(sys.argv)>1 and stage not in sys.argv[1:]:continue
            for ext in [0,1]:
                path=P/f'{stage}{ext}.npz'
                jobs=[(ext,k) for k in range(N)]
                print('start',stage,ext,flush=True)
                pred=np.stack(list(pool.map(globals()[stage],jobs)))
                if stage=='outer':
                    ref=np.load(G/'p0/phone'/('coverage.npz' if ext else 'outer.npz'))['pred']
                    np.testing.assert_array_equal(pred[:,0,0,:512],(ref if ext else ref[1])[:N])
                if not ext and stage=='pseudo':
                    old=np.load(G/'capacity/predictions.npz')['pred'][:N,:,0,1,:2]
                    np.testing.assert_array_equal(old.swapaxes(1,2),pred[:,:2])
                if not ext and stage=='diag':
                    ref=np.load(P.parent/'reviewer_followup/phone_leaf1.npz')['pred']
                    np.testing.assert_array_equal(pred[:,1:,0],ref[:,:N,:2,:,:2].transpose(1,2,0,3,4,5,6))
                keys={'labels':tags[ext],'folds':folds[ext]} if stage=='pseudo' else {}
                np.savez_compressed(path,pred=pred,arms=ARMS,methods=METHODS if stage!='pseudo' else METHODS[:1],
                    record=(t if stage=='outer' else d.iloc[trainsets[ext] if stage=='pseudo' else trainsets[0]]).record.to_numpy(),
                    seeds=np.arange(N)+{'diag':101,'outer':1101,'pseudo':5101}[stage],**keys)
                print(path.name,pred.shape,flush=True)
