"""Fixed, paired experiments. No model selection."""
from pathlib import Path
import warnings,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

P=Path(__file__).resolve().parent
M=P.parent/'partial_choice_20261212'
G=P.parent/'generalization_20261212'
U=G/'usc'
CACHE=M.parents[4]/'data'/'ExtraSensory_intake'
ROOT=CACHE/M.name
sys.path.insert(0,str(G))
from models import estimator,CHOICES
ALG=(*CHOICES,'svc')
NEW=['rms','center','x2','x4','x8']
def fit(name,seed,x,y):
    model=(make_pipeline(StandardScaler(),SVC(C=1,class_weight='balanced')) if name=='svc' else estimator(name,seed))
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        return model.fit(x,y)

def phone(part):
    d=pd.read_csv(M/'records.csv').query('part==@part').reset_index(drop=True)
    z=np.load(ROOT/f'{part}.npz')
    np.testing.assert_array_equal(z['record'],d.record)
    x=np.empty((len(d),3,119),np.float32)
    x[:,:,:66]=z['acc'][:,1]
    x[:,:,66:118]=z['natural']
    x[:,:,118]=z['latitude'][:,None]
    return d,x

def setup():
    global d,t,x,xt,acc,wide,shift,roles,us,ux,usshift,ur,us_seeds,tags,folds
    d,x=phone('dev')
    t,xt=phone('locked')
    z=np.load(ROOT/'dev.npz')
    w=np.load(ROOT/'width/dev.npz')
    add=np.load(ROOT/'reviewer_actions.npz')
    for a in (w,add): np.testing.assert_array_equal(a['record'],d.record)
    acc=dict(zip(['native','g','rms'],z['acc'].swapaxes(0,1)))
    acc.update(zip(NEW[1:],add['features']))
    for name in ['native','x2','x4','x8']:
        mask=d.platform.eq('iphone').to_numpy()
        np.testing.assert_array_equal(acc[name][mask],acc['g'][mask])
    wide=w['audio'][1]
    shift=z['shifts'][:,3]
    roles=pd.Index(d.record).get_indexer(pd.read_csv(M/'roles.csv').query('direction==0')[['A','B','C']].to_numpy().ravel()).reshape(3,-1,3)
    us=pd.read_csv(U/'files.csv').query("part=='dev' and include==1").reset_index(drop=True)
    u=np.load(CACHE/G.name/'usc.npz')
    ux=u['x'][:,us.record]
    usshift=u['shifted'][us.record]
    ar=np.load(U/'move.npz')
    np.testing.assert_array_equal(ar['record'],us.record)
    ur=ar['roles'][0]
    us_seeds=ar['seeds']
    cap=np.load(G/'capacity/predictions.npz')
    np.testing.assert_array_equal(cap['record'],d.record)
    tags,folds=cap['tags'][:,1],cap['folds']
    for r,table in [(ur,us),(roles,d)]:
        for v in r:
            np.testing.assert_array_equal(np.sort(v.ravel()),np.arange(len(table)))
            for col in ['person','class_id']:
                assert not np.ptp(table[col].to_numpy()[v],axis=1).any()

def design(data,m,width):
    if data=='usc':
        f=ux[2*width+int(m=='center')].copy()
        if m=='rms':
            # All 32 features are positively homogeneous, including norm summaries.
            rms=np.sqrt((f[:,:,:3]**2+f[:,:,4:7]**2).mean(-1,keepdims=True))
            assert rms.min()>0
            f[:,:,:32]/=rms
        return us,f,ur,slice(32,None),usshift
    f=x.copy()
    f[:,:,:66]=acc[m]
    if width: f[:,:,66:118]=wide
    return d,f,roles,slice(66,118),shift

def intervene(job):
    data,name,m,k,width=job
    table,f,r,cols,moved=design(data,m,width)
    seed=us_seeds[k] if data=='usc' else 101+k
    out=np.full((2,2,1 if width else 2,len(table),2),-1,np.int8)
    for a,b,c in r.transpose(0,2,1):
        train=f[c].copy()
        idx=np.stack([a,b])
        target=f[idx][:,:,[0,2]]
        tests=[target]
        if not width:
            q=target.copy()
            q[...,cols]=moved[idx]
            tests.append(q)
        tests=np.stack(tests)
        for j,donor in enumerate(idx):
            train[:,1,cols]=f[donor,1,cols]
            model=fit(name,seed,train.reshape(-1,f.shape[-1]),table.class_id.to_numpy()[c].repeat(3))
            val=model.predict(tests.reshape(-1,f.shape[-1])).reshape(len(tests),2,len(a),2)
            for side,rows in enumerate(idx):
                dest=out[side,int(side==j)]
                assert (dest[:,rows]==-1).all()
                dest[:,rows]=val[:,side]
    assert out.min()>=0
    return job,out

def outer(job):
    name,k=job
    p=np.full((len(t),3),-1,np.int8)
    trainf=[]
    from models import scores
    for i in range(5):
        a,b=d.fold!=i,t.fold==i
        assert not set(d.person[a])&set(t.person[b]) and not set(d.record[a])&set(t.record[b])
        tx=x[a].reshape(-1,119)
        y=d.class_id[a].to_numpy().repeat(3)
        model=fit(name,1101+k,tx,y)
        p[b]=model.predict(xt[b].reshape(-1,119)).reshape(-1,3)
        trainf.append(scores(y,model.predict(tx),15)[0])
    assert p.min()>=0
    return p,trainf

def pseudo(j):
    a=x.reshape(-1,119)
    y=tags[j].repeat(3)
    out=np.full((2,len(a)),-1,np.int8)
    for m in range(2):
        for i in range(3):
            tr=folds[j,m]!=i
            model=fit('svc',0,a[tr],y[tr])
            out[m,~tr]=model.predict(a[~tr])
    assert out.min()>=0
    return out

def experiment(pool,data,name,methods,n):
    path=P/f'{data}_{name}.npz'
    table=us if data=='usc' else d
    seeds=us_seeds if data=='usc' else np.arange(101,101+n)
    out=np.full((2,n,len(methods),2,3,len(table),2),-1,np.int8)
    jobs=[(data,name,m,k,i) for k in range(n) for m in methods for i in (0,1)]
    for j,((_,_,m,k,i),p) in enumerate(pool.map(intervene,jobs)):
        out[:,k,methods.index(m),:,slice(2,3) if i else slice(0,2)]=p
    assert out.min()>=0
    np.savez_compressed(path,pred=out,methods=methods,record=table.record,seeds=seeds)
    print(path.name,len(jobs)*6,flush=True)

if __name__=='__main__':
    setup()
    with ProcessPoolExecutor(8,initializer=setup) as pool:
        base=np.load(P.parent/'stat_review/reverse.npz')['pred']
        for m,idx in [('g',1),('native',0)]:
            for i in [0,1]:
                _,res=intervene(('phone','leaf1',m,0,i))
                np.testing.assert_array_equal(res,base[:,0,idx,:,2:3] if i else base[:,0,idx,:,:2])
        print('baseline matched',flush=True)
        experiment(pool,'phone','leaf1',NEW,40)
        experiment(pool,'usc','leaf1',['raw','center','rms'],30)
        for name in ALG[1:]:
            experiment(pool,'phone',name,['native','g'],1 if name in ['linear','svc'] else 40)
        stats={}
        for name in ALG:
            values=list(pool.map(outer,[(name,k) for k in range(1 if name in ['linear','svc'] else 40)]))
            stats[name],stats[name+'_train']=map(np.stack,zip(*values))
            if name=='leaf1':
                np.testing.assert_array_equal(stats[name],np.load(G/'p0/phone/outer.npz')['pred'][1])
            print('outer',name,flush=True)
        stats['pseudo']=np.stack(list(pool.map(pseudo,range(40))))
        np.savez_compressed(P/'held.npz',record=t.record,**stats)
        print('done',flush=True)
