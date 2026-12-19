from actions import P,M,G,CACHE,ROOT,OUT,sys,np,pd,ProcessPoolExecutor
R=P.parent/'reviewer_followup'
sys.path.insert(0,str(R))
import train as prev

METHODS=['base','rms','center','direction']

def init():
    global data
    prev.setup()
    data={}
    for dataset in ['phone','usc']:
        mobile=dataset=='phone'
        methods={}
        for m in METHODS:
            src=('g' if mobile else 'raw') if m=='base' else ('center' if m=='direction' else m)
            table,f,roles,sl,move=prev.design(dataset,src,0)
            if m=='direction':
                if mobile: f[:,:,:66]=np.load(OUT/'dev.npz')['acc'][1]
                else: f[:,:,:32]=np.load(OUT/'usc.npz')['acc'][table.record]
            methods[m]=f
        data[dataset]=table,methods,roles,sl,move,(np.arange(101,141) if mobile else prev.us_seeds)

def trace(model,train,q,y,labels):
    # Each leaf is pure, bootstrap off. All matching training members have the same weight.
    leaf=model.apply(np.concatenate([train,q]))
    leaf+=np.arange(leaf.shape[1])*(leaf.max()+1)
    fit,target=leaf[:len(train)],leaf[len(train):]
    count=np.bincount(fit.ravel())
    cls=np.full(len(count),-1,np.int8)
    cls[fit]=labels[:,None]
    assert (cls[fit]==labels[:,None]).all()
    votes=cls[target]
    k=len(model.classes_)
    np.testing.assert_array_equal(model.classes_,np.arange(k))
    prob=np.bincount((votes+np.arange(len(q))[:,None]*k).ravel(),minlength=len(q)*k).reshape(-1,k)/128
    assert (prob.sum(1)==1).all()
    paired=np.tile(np.repeat(fit[1::3],2,axis=0),(len(q)//(2*len(fit[1::3])),1))
    mid=((target==paired)/count[target]).mean(1)
    real=(votes==y[:,None]).mean(1)
    assert (mid<=real+1.e-12).all()
    return prob.argmax(1),real,mid

def work(job):
    dataset,m,k=job
    table,feat,r,sl,move,seeds=data[dataset]
    f=feat[m]
    y=table.class_id.to_numpy()
    out=np.full((2,2,3,len(f),2),-1,np.int8)
    motions=np.full((2,len(f),2),-1,np.int8)
    stats=np.zeros((2,2,2,2,len(f)),float)
    for turn,(a,b,c) in enumerate(r.transpose(0,2,1)):
        ids=np.stack([a,b])
        train=f[c].copy()
        target=f[ids][:,:,[0,2]]
        moved=target.copy()
        moved[...,sl]=move[ids]
        disturbed=target.copy()
        offset=1+(k+turn*31)%(len(a)-1)
        disturbed[...,sl]=np.roll(target[...,sl],offset,axis=1)
        queries=np.stack([target,moved,disturbed]).reshape(-1,f.shape[-1])
        truth=np.tile(y[ids].ravel().repeat(2),3)
        labels=y[c].repeat(3)
        model=prev.fit('leaf1',seeds[k],train[:,:,:sl.start].reshape(-1,sl.start),labels)
        for side,ii in enumerate(ids):
            motions[side,ii]=model.predict(target[side,...,:sl.start].reshape(-1,sl.start)).reshape(-1,2)
        for j,idx in enumerate(ids):
            train[:,1,sl]=f[idx,1,sl]
            tr=train.reshape(-1,f.shape[-1])
            model=prev.fit('leaf1',seeds[k],tr,labels)
            hard,right,paired=trace(model,tr,queries,truth,labels)
            if k==0: np.testing.assert_array_equal(hard,model.predict(queries))
            for side,ii in enumerate(ids):
                own=int(j==side)
                out[side,own][:,ii]=hard.reshape(3,2,len(a),2)[:,side]
                for v,arr in enumerate([right,paired]):
                    stats[side,own,:,v][:,ii]=arr.reshape(3,2,len(a),2)[:2,side].mean(-1)
    assert out.min()>=0 and motions.min()>=0
    return job,out,motions,stats.mean(0)

def compare(dataset,p):
    file=np.load(R/f'{dataset}_leaf1.npz')
    if dataset=='usc':
        ref=file['pred'][:,:,[0,2,1]]
    else:
        ref=np.concatenate([np.load(P.parent/'stat_review/reverse.npz')['pred'][:,:,1:2],file['pred'][:,:,:2]],axis=2)
    np.testing.assert_array_equal(p[:,:,:3,:,:2],ref[:,:,:,:,:2])

if __name__=='__main__':
    init()
    with ProcessPoolExecutor(8,initializer=init) as pool:
        for dataset,(tab,_,_,_,_,seeds) in data.items():
            pred=np.empty((2,len(seeds),4,2,3,len(tab),2),np.int8)
            motion=np.empty((2,len(seeds),4,len(tab),2),np.int8)
            stat=np.empty((len(seeds),4,2,2,2,len(tab)),float)
            jobs=[(dataset,m,k) for k in range(len(seeds)) for m in METHODS]
            for n,((_,m,k),a,b,c) in enumerate(pool.map(work,jobs),1):
                j=METHODS.index(m)
                pred[:,k,j]=a
                motion[:,k,j]=b
                stat[k,j]=c
                if n%40==0: print(dataset,n,len(jobs),flush=True)
            compare(dataset,pred)
            np.savez_compressed(P/f'{dataset}.npz',pred=pred,motion=motion,votes=stat,methods=METHODS,record=tab.record,seeds=seeds)
            print('matched all baseline decisions',dataset,flush=True)
