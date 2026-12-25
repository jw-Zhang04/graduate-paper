#!/usr/bin/env python3
"""Read-only, single-CPU-thread graduation-project pilot. See README.md for scope, commands and limitations."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import time,sys,copy,json
from pathlib import Path
from zipfile import ZipFile
from itertools import combinations
import numpy as np,pandas as pd,torch
from sklearn.ensemble import ExtraTreesClassifier
from torch import nn
t0=time.monotonic()
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
S=Path('studies/kd_joint_20261220').resolve()
sys.path.insert(0,str(S/'selection'));import cohorts
sys.path.insert(0,str(S/'mechanism_20261222/projection'));import targets as pr
from inputs import teacher_features
RIVAL=(len(sys.argv)>1 and sys.argv[1]=='rival')
AUDIT=(len(sys.argv)>1 and sys.argv[1]=='audit')
REP=int(sys.argv[2]) if RIVAL else 0 if AUDIT else int(sys.argv[1]) if len(sys.argv)>1 else 0
assert REP in (0,1)
def slowds(ds):
    dest=S/'selection/results'/ds
    d=pd.read_csv(dest/'train.csv.gz');test=pd.read_csv(dest/'evaluation.csv.gz')
    e=test.paired_row.to_numpy(); assert (e>=0).all()
    if ds=='KU':
        rawd,x,_=cohorts.ku_windows(True)
        pd.testing.assert_frame_equal(d,rawd)
        yield 'KU',d,x,e,dest/'targets.npz'
    else:
        act=['dws','ups','wlk','jog','std','sit'];n=len(d);total=[None]*n;body=[None]*n
        with ZipFile('data/MotionSense_A_DeviceMotion.zip') as z:
            for (p,y,t),g in d.groupby(['person','y','trial']):
                f=pd.read_csv(z.open(f'A_DeviceMotion_data/{act[y]}_{t}/sub_{p}.csv'))
                grav,usr,gyro=[f[[nm+'.'+a for a in 'xyz']].to_numpy() for nm in ('gravity','userAcceleration','rotationRate')]
                a=np.c_[grav+usr,gyro];b=np.c_[usr,gyro]
                for ix,start in zip(g.index,g.start):
                    total[ix]=a[start:start+100];body[ix]=b[start:start+100]
        yield 'MOT-total',d,np.stack(total).astype('f'),e,S/'motion_kd/results/targets.npz'
        yield 'MOT-body',d,np.stack(body).astype('f'),e,None

def teach(X,y,fold,cache):
    keys={d:[np.full((len(y),len(np.unique(y))),np.nan,dtype='f') for i in range(4)] for d in (32,64)}
    old=np.load(cache) if cache is not None else None
    for h,j in combinations(range(4),2):
        train=~np.isin(fold,[h,j])
        for dim in [32,64]:
            if dim==64 and old is not None: continue
            mod=ExtraTreesClassifier(n_estimators=128,min_samples_leaf=5,criterion='entropy',max_features=8,
                        class_weight='balanced',random_state=7201,n_jobs=1).fit(X[train,:dim],y[train])
            for hold,sc in [(h,j),(j,h)]:
                use=fold==sc;p=mod.predict_proba(X[use,:dim]).astype('f').astype(float)
                p=np.sqrt(p.clip(1e-9));p/=p.sum(1,keepdims=True);keys[dim][hold][use]=p
    if old is not None:
        for h in range(4):keys[64][h][fold!=h]=old[f'E{h}']
        old.close()
    return keys
class Student(nn.Module):
    def __init__(self):
        super().__init__();self.conv=nn.Sequential(nn.Conv1d(3,12,7,2,3,bias=False),nn.BatchNorm1d(12),nn.ReLU(),nn.Conv1d(12,24,5,2,2,bias=False),nn.BatchNorm1d(24),nn.ReLU());self.head=nn.Linear(49,6)
    def forward(self,x,s):
        a=self.conv(x);return self.head(torch.cat([a.mean(2),a.amax(2),s],axis=1))
def calc(y,yp,p):
    m=np.bincount(6*y+yp,minlength=36).reshape(6,6)
    return 200*m.diagonal()/np.maximum(1,m.sum(0)+m.sum(1))
def go(key,d,x,ev,cache):
    print('START',key,len(d),len(ev),round(time.monotonic()-t0,1),flush=True)
    X=teacher_features(x);fold=d.fold.to_numpy(); y=d.y.to_numpy(); k=6
    p=d.person.to_numpy();T=teach(X,y,fold,cache); print('TARGETS',key,round(time.monotonic()-t0,1),flush=True)
    a=x[:,:,:3];rs=np.sqrt((a*a).mean((1,2)));xx=torch.from_numpy((a/rs[:,None,None]).transpose(0,2,1).copy()); rr=np.log(rs); allrows=[]
    for h in range(4):
        it=np.flatnonzero(fold!=h);et=ev[fold[ev]==h];t=d.iloc[it].reset_index(drop=True);yt=y[it];pt=p[it]
        assert not set(pt)&set(p[et]);oh=np.eye(k)[yt];w=1/t.groupby(['person','y']).y.transform('size').to_numpy();w/=w.sum()
        Q={'CE':oh,'LS':.9*oh+.1/6}
        for dim in [32,64]:
            e=T[dim][h][it].copy();assert np.isfinite(e).all()
            parts=pr.teacher_parts(e,t)
            if RIVAL:
                one,riv,od=parts;g=t.groupby(['person','y']).ngroup().to_numpy()
                m=(.5*pr.balance_mass(od,g,w,(.1*(1-1/k))/.5))[:,None]
                Q[f'K{dim}']=(1-m)*one+m*riv
                fixed=pr.projected(parts,t,w)[0]
                np.testing.assert_allclose((Q[f'K{dim}']*one).sum(1),(fixed*one).sum(1),atol=1e-12,rtol=0)
            else:
                Q[f'K{dim}']=pr.projected(parts,t,w)[0]
        # all arms see exactly the same balanced stream and architecture. Inputs from current window only.
        rng=np.random.default_rng([20261226+REP,h]); draw=rng.choice(len(it),size=(180,64),p=w,replace=True)
        sr=rr[it];mu=(w*sr).sum();sd=np.sqrt((w*(sr-mu)**2).sum())
        zz=(rr[it]-mu)/sd
        G=lambda q: np.einsum('i,ik->k',w*zz,q)
        gls=G(Q['LS']);gdiff=G(Q['K64']-Q['K32']);graw=G(.5*(T[64][h][it].astype(float)-T[32][h][it].astype(float)))
        gm=G(Q['K64']-Q['LS'])
        print('FORCING',key,h,'LS',round(np.linalg.norm(gls),6),'K6-K3',round(np.linalg.norm(gdiff),6),'ratio%',round(100*np.linalg.norm(gdiff)/np.linalg.norm(gls),4),'rawmix_ratio%',round(100*np.linalg.norm(graw)/np.linalg.norm(gls),4),'K6-LS_ratio%',round(100*np.linalg.norm(gm)/np.linalg.norm(gls),4),flush=True)
        if AUDIT:
            tg={}
            for name,g in [('global',np.zeros(len(it),dtype=int)),('class',yt),('personclass',t.groupby(['person','y']).ngroup().to_numpy())]:
                for dim in (32,64):
                    one,riv,od=pr.teacher_parts(T[dim][h][it],t)
                    m=(.5*pr.balance_mass(od,g,w,(.1*(1-1/k))/.5))[:,None]
                    tg[name,dim]=(1-m)*one+m*riv
                    assert abs((w*(1-(tg[name,dim]*one).sum(1))).sum()-.1*(1-1/k))<1e-8
            for dim in (32,64): tg['P2',dim]=Q[f'K{dim}']
            V=[]
            for name in ['global','class','personclass','P2']:
                dq=tg[name,64]-tg[name,32]; gg=G(dq)
                V.append((name,round(100*np.linalg.norm(gg)/np.linalg.norm(gls),5),round(np.sqrt((w*np.square(dq).sum(1)).sum()),6)))
            print('STAGES',key,h,V,flush=True)
            continue
        ss=torch.from_numpy(((rr-mu)/sd).astype('f')[:,None]);trX=xx[it];teX=xx[et]; yp=y[et];pp=p[et];tx0=ss[it];ex0=ss[et]
        torch.manual_seed(4601+101*REP+h); initial=Student()
        for A in [0,1]:
            tx=tx0*A;ex=ex0*A
            for arm,q in Q.items():
                if RIVAL and arm in ['CE','LS']:continue
                q=torch.from_numpy(q.astype('f'));net=copy.deepcopy(initial);opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
                for n,idx in enumerate(draw,1):
                    net.train();opt.zero_grad(set_to_none=True);v=net(trX[idx],tx[idx]);loss=-(q[idx]*torch.log_softmax(v,1)).sum(1).mean();loss.backward();opt.step()
                    if n in (90,180):
                        with torch.inference_mode():
                            net.eval();log=torch.cat([net(teX[j:j+256],ex[j:j+256]) for j in range(0,len(et),256)]).numpy();pred=log.argmax(1)
                        for pers in np.unique(pp):
                            mask=pp==pers; z=calc(yp[mask],pred[mask],pers);allrows.append([h,int(pers),A,arm,n,*z])
        print('FOLD',key,h,round(time.monotonic()-t0,1),flush=True)
    if not allrows:return
    out=pd.DataFrame(allrows,columns=['h','p','amp','arm','step',*range(6)]);out['f']=out[list(range(6))].mean(1)
    for step in (90,180):
        q=out[out.step==step];tab=q.pivot(index=['h','p'],columns=['amp','arm'],values='f');means=tab.mean().round(4)
        amp=tab[1]-tab[0];g=[tab[i].K64-tab[i].K32 for i in [0,1]];did=g[1]-g[0]
        if RIVAL:
            print("RIVAL_DATA",key,step,"rep",REP,"mean",[(str(k),v) for k,v in means.items()],"DID",round(did.mean(),4),"fold",did.groupby(level=0).mean().round(4).tolist(),"positive",int((did>0).sum()),"pair",np.round(did.to_numpy(),3).tolist(),flush=True)
            continue
        print('DATA',key,step,'rep',REP,'mean',[(str(k),v) for k,v in means.items()],'AMP',amp.mean().round(4).to_dict(),'KDgap',[round(v.mean(),4) for v in g],'DID',round(did.mean(),4),'fold',did.groupby(level=0).mean().round(4).tolist(),'positive',int((did>0).sum()),'pair',np.round(did.to_numpy(),3).tolist(),'LS-AMP-persons',int((amp.LS>0).sum()),'KD6-LS-amp person',int((tab[1].K64>tab[1].LS).sum()),flush=True)
        if step==180:
            ac=q.groupby(['amp','arm'])[list(range(6))].mean();by=(ac.loc[1,'LS']-ac.loc[0,'LS']).round(3).tolist();c=((ac.loc[1,'K64']-ac.loc[1,'K32'])-(ac.loc[0,'K64']-ac.loc[0,'K32'])).round(3).tolist();print('CLASS',key,'amp-LS',by,'interaction',c,flush=True)
    print('DONE',key,round(time.monotonic()-t0,1),flush=True)
for ds in ('KU','MOT'):
    for args in slowds(ds):go(*args)
