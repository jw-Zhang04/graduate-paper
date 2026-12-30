"""Paired student-side input intervention, all prior matrices kept fixed."""
from time_task import *
def load_uci():
    # Development IDs only. No official test subject.
    ids=((7,23,8,14,1),(6,22,27,21),(11,16,17,15),(19,25,26,5))
    fold={p:h for h,ps in enumerate(ids) for p in ps}
    with ZipFile(DATA/'UCI-HAR.zip') as outer, ZipFile(io.BytesIO(outer.read('UCI HAR Dataset.zip'))) as inner:
        def read(s,T=np.float32):
            with inner.open('UCI HAR Dataset/train/'+s+'_train.txt') as f:
                return np.loadtxt(f,dtype=T)
        person=read('subject',int)
        keep=np.isin(person,list(fold))
        d=pd.DataFrame(dict(person=person[keep],fold=[fold[i] for i in person[keep]],y=read('y',int)[keep]-1))
        x=np.stack([read('Inertial Signals/'+a+'_'+c)[keep] for a in ('body_acc','body_gyro') for c in 'xyz'],2)
    assert x.shape==(5902,128,6)
    return d,x,np.arange(len(d))

def load_mot():
    idx=P/'selection/results/MOT'
    d=pd.read_csv(idx/'train.csv.gz')
    ev=pd.read_csv(idx/'evaluation.csv.gz')
    rows=ev.paired_row.to_numpy()
    for col in ['person','trial','y','start']:
        assert np.array_equal(d[col].values[rows],ev[col])
    f=pd.read_csv(M/'folds.csv')
    d['fold']=d.person.map(f[f.ds=='MOT'].set_index('person').fold).astype(int)
    x=np.empty((len(d),100,6),'f')
    with ZipFile(DATA/'MotionSense_A_DeviceMotion.zip') as z:
        for (p,t,y),ix in d.groupby(['person','trial','y']).indices.items():
            tag=('dws','ups','wlk','jog','std','sit')[y]
            with z.open(f'A_DeviceMotion_data/{tag}_{t}/sub_{p}.csv') as ff:
                r=pd.read_csv(ff)
            def sig(k):
                return r[[k+'.'+c for c in 'xyz']].values
            full=np.c_[sig('userAcceleration'),sig('rotationRate')]
            x[ix]=full[d.start.values[ix,None]+np.arange(100)]
    assert (x.shape,len(ev))==((13952,100,6),10709)
    return d,x,rows

def dataset(ds):
    path=CACHE/(ds+'_body.npz')
    if not path.exists():
        d,x,ev=load_mot() if ds=='MOT' else load_uci()
        assert np.isfinite(x).all() and d.groupby('person').fold.nunique().max()==1
        assert d.iloc[ev].groupby('person').y.nunique().min()==6
        d=d[['person','fold','y']].astype(int)
        np.savez(path,d=d.to_numpy(),x=x,ev=ev)
    with np.load(path) as z:
        return pd.DataFrame(z['d'],columns=['person','fold','y']),z['x'],z['ev']

def normalized(a):
    return (a/a.square().mean((1,2),keepdim=True).sqrt()).contiguous()

def stream_g(ds,h,seed):
    d,x,ev=dataset(ds)
    train=np.flatnonzero(d.fold.to_numpy()!=h)
    test=ev[d.fold.values[ev]==h]
    t=d.iloc[train].reset_index(drop=True)
    e=d.iloc[test].reset_index(drop=True)
    assert set(t.person).isdisjoint(e.person)
    rng=np.random.default_rng([seed, h, int(ds=='UCI')])
    n=BATCH*STEPS
    ix=np.concatenate([rng.permutation(len(t)) for _ in range((n+len(t)-1)//len(t))])[:n]
    g=t.groupby(['person','y']).ngroup().values
    wt=(1/np.bincount(g)[g])[ix].reshape(STEPS,BATCH)
    wt=(wt/wt.sum(1,keepdims=True)).reshape(-1)
    # Replay precisely the same random SO(3) rotation and temporal warp on both modalities.
    torch.manual_seed(seed*100+h)
    def transform():
        raw=torch.from_numpy(x[train].transpose(0,2,1).copy())
        for ids in np.array_split(ix,30):
            b=raw[ids]
            st=torch.get_rng_state()
            acc=augment(b[:,:3])
            torch.set_rng_state(st)
            gyro=augment(b[:,3:])
            yield torch.cat([acc,gyro],1)
    a=torch.cat(list(transform()))
    z=normalized(torch.from_numpy(x[test,:,:3].transpose(0,2,1).copy()))
    return t,e,ix,wt,a,z


def body(job):
    ds,h,seed=job
    t,e,ix,wt,a,z=stream_g(ds,h,seed)
    x=normalized(a[:,:3])
    q=torch.from_numpy(target(centers(ds,h,seed)['6'],t.y.values[ix]))
    w=torch.tensor(wt,dtype=torch.float32)
    tt,mask=targets_time(ds,h,seed,t,ix,a)
    del a
    # Same tests, class labels and stream. Only the visible accelerometer view changes.
    y=t.y.values[ix]
    one=F.one_hot(torch.from_numpy(y),6).float()
    arms={'R66':q,'R33':torch.from_numpy(target(centers(ds,h,seed)['3'],y)),'CE':one,'LS10':.9*one+.1/6}
    for k,v in arms.items():fit(ds,h,seed,'base','Body'+k,x,z,e,w,one,v)
    for k,v in tt.items():
        tag='Body'+k
        train_aux(ds,h,seed,'base',tag,x,z,e,w,q,{tag:v},mask)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    from inputs_edge import dataset as full
    for ds in SETS:
        t,a,e=dataset(ds)
        t2,b,e2=full(ds)
        assert t.equals(t2) and np.array_equal(e,e2) and np.array_equal(a[:,:,3:],b[:,:,3:])
        assert np.max(abs(a[:,:,:3]-b[:,:,:3]))>.1
        del a,b
    parallel(body,[(d,h,s) for s,h,d in product(SEEDS,range(4),SETS)],args.workers)

