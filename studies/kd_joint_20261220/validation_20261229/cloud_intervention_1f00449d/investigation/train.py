"""Source-side controlled pilot, not a reproduction of historical training. No fold 0."""
from prepare import *
from mirror import fit
sys.path[:0]=[str(ROOT/'base_ce'),str(ROOT/'phase1')]
from model import Student,augment
from inputs import teacher_features
import torch,time
from sklearn.ensemble import ExtraTreesClassifier
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
STEPS,BATCH=450,48
SEEDS=[36101,36102]
def priors(t,x,k):
    X=teacher_features(x);y=t.y.values
    groups=np.random.default_rng(36100).permutation(np.unique(t.person))
    p=np.zeros((len(t),k));resp={}
    # Class-dependent teacher priors from aligned cross-fitted predictions.
    cells=t.groupby(['person','y']).ngroup().values
    w=1/np.bincount(cells)[cells]
    for ch in [3,6]:
        for sub in np.array_split(groups,3):
            mask=t.person.isin(sub).values
            assert len(set(t.person[mask])&set(t.person[~mask]))==0
            m=ExtraTreesClassifier(n_estimators=128,criterion='entropy',min_samples_leaf=5,max_features='sqrt',class_weight='balanced',random_state=7201,n_jobs=1)
            m.fit(X[~mask,:ch//3*32],y[~mask])
            p[mask]=m.predict_proba(X[mask,:ch//3*32])
        q=np.sqrt(np.maximum(p,1e-9));q/=q.sum(1,keepdims=True)
        q[np.arange(len(y)),y]=0
        R=np.eye(k)[y].T@(w[:,None]*q);R/=R.sum(1,keepdims=True)
        resp['P'+str(ch)]=R
        resp['err'+str(ch)]=q.sum(1)
    return resp
def run(ds,h):
    d,x=get(ds);k=d.y.nunique()
    m=d.fold!=h
    t=d[m].reset_index(drop=True);u=d[~m].reset_index(drop=True)
    assert not set(t.person)&set(u.person)
    r=priors(t,x[m],k)
    B=.1*(1-1/k)
    # No trial- or gyro-dependent test features.
    raw=torch.tensor(x[:,:,:3]).transpose(1,2).contiguous()
    raw/=raw.square().mean((1,2),keepdim=True).sqrt()
    ev=raw[(~m).values]
    xtr=raw[m.values]
    cells=t.groupby(['person','y']).ngroup().values
    pi=np.ones(k)/k
    assert t.groupby('person').y.nunique().eq(k).all()
    meta,sol=fit(r['P6'],pi)
    stem=f'{ds}_{h}'
    pd.DataFrame([dict(ds=ds,h=h,**meta)]).to_csv(OUT/'runs'/(stem+'.csv'),index=False)
    if sol:r.update(Plus=sol['plus'],Minus=sol['minus'])
    np.savez_compressed(OUT/'runs'/(stem+'.npz'),**r,pi=pi,train_idx=t.row,eval_idx=u.row,y=u.y,subject=u.person)
    for seed in SEEDS:
        rng=np.random.default_rng([seed,h])
        n=STEPS*BATCH
        ii=np.concatenate([rng.permutation(len(t)) for _ in range(1+n//len(t))])[:n]
        gid=cells[ii];y=t.y.values[ii]
        wt=1/np.bincount(gid)[gid];wt*=STEPS/wt.sum()
        assert np.max(abs(np.bincount(y,wt)/STEPS-pi))<1e-9
        w=torch.tensor(wt,dtype=torch.float32)
        torch.manual_seed(seed*10+h)
        xb=torch.cat([augment(xtr[i]) for i in np.array_split(ii,30)])
        eye=np.eye(k)[y]
        q={a:(1-B)*eye+B*r[a][y] for a in ['P3','P6','Plus','Minus'] if a in r}
        # Secondary arms vary the mass for each training window. Keep the same mass in every person-action cell on average.
        for ax in ['3','6']:
            err=r['err'+ax][ii];mu=np.bincount(gid,err*wt)/np.bincount(gid,wt)
            mass=B*err/mu[gid]
            # Cap at 1/2, adjust the scale within cell to preserve its total wrong-class mass.
            rawmax=float(mass.max())
            for cell in np.unique(gid[mass>.5]):
                ids=gid==cell;v=mass[ids].copy();lo,hi=1.,2.
                while np.minimum(hi*v,.5).mean()<B:hi*=2
                for _ in range(60):
                    mid=(lo+hi)/2
                    if np.minimum(mid*v,.5).mean()<B:lo=mid
                    else:hi=mid
                mass[ids]=np.minimum(v*hi,.5)
            assert abs(np.bincount(gid,mass)/np.bincount(gid)-B).max()<1e-9 and mass.max()<=.5
            print('mass',stem,seed,ax,rawmax,int((mass==.5).sum()),flush=True)
            q['M'+ax]=eye+(r['P'+ax][y]-eye)*mass[:,None]
        for a,lab in q.items():
            target=OUT/'runs'/(stem+f'_{seed}_{a}.npz')
            if target.exists():continue
            tick=time.time()
            assert lab.min()>=0 and abs(lab.sum(1)-1).max()<1e-8
            torch.manual_seed(seed)
            net=Student('motion',k,width=1)
            opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
            sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0003)
            Y=torch.tensor(lab,dtype=torch.float32)
            torch.manual_seed(seed+5999)
            curve=[]
            for j in range(STEPS):
                b=slice(j*BATCH,(j+1)*BATCH)
                opt.zero_grad(set_to_none=True)
                l=-((Y[b]*net(xb[b]).log_softmax(1)).sum(1)*w[b]).sum()
                l.backward();opt.step();sch.step()
                curve.append(float(l.detach()))
            net.eval()
            with torch.no_grad():z=torch.cat([net(xx) for xx in ev.split(192)]).numpy()
            assert np.isfinite(z).all()
            torch.save(net.state_dict(),target.with_suffix('.pt'))
            np.savez_compressed(target,logits=z,loss=curve)
            print(target.stem,round(time.time()-tick,2),flush=True)
if __name__=='__main__':
    for h in [1,2,3]:
        for ds in FILES:run(ds,h)

