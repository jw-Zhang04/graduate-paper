"""Paired pilot. Only the calls to score() look at the outer labels, once at the end."""
from inputs_edge import *
from torch import nn
from torch.nn import functional as F
import time, multiprocessing as mp, argparse

class FCN(nn.Module):
    """Wang et al. 8/5/3. 1 x k kernels, channels-last storage for CPU."""
    def __init__(self):
        super().__init__()
        c=[5,128,256,128]
        self.f=nn.Sequential(*[u for i,k in enumerate((8,5,3)) for u in
            (nn.Conv2d(c[i],c[i+1],(1,k),padding='same'),nn.BatchNorm2d(c[i+1]),nn.ReLU())])
        self.head=nn.Linear(c[-1],6)
        self.to(memory_format=torch.channels_last)
    def forward(self,x):
        d=F.pad(x.diff(dim=2).norm(dim=1,keepdim=True),(1,0))
        x=torch.cat((x,x.norm(dim=1,keepdim=True),d),1)
        return self.head(self.f(x.unsqueeze(2).to(memory_format=torch.channels_last)).mean((2,3)))

def build(arch):
    if arch=='FCN': return FCN()
    if arch in ('Light','Tinier'):
        from light import Light
        return Light(arch)
    return Student('motion',6,width={'half':0.5,'base':1,'wide':2}[arch])

def score(logit,e):
    lp=logit.double().log_softmax(1).numpy()
    y=e.y.values
    pred=lp.argmax(1)
    i2=np.argsort(-lp,axis=1,kind='stable')[:,:2]
    out=[]
    for p,idx in e.groupby('person').indices.items():
        a=y[idx]
        b=pred[idx]
        mat=np.bincount(6*a+b,minlength=36).reshape(6,6)
        f=200*mat.diagonal()/(mat.sum(0)+mat.sum(1))
        out.append(dict(subject=p,n=len(idx),F1=f.mean(),acc=100*(a==b).mean(),
                   NLL=-lp[idx,a].mean(),top2=100*(i2[idx]==a[:,None]).any(1).mean(),
                   **{f'F1_{j}':v for j,v in enumerate(f)}))
    return pd.DataFrame(out)

def fit(ds,h,seed,arch,loss,x,z,e,w,one,q):
    name=f'{ds}_{h}_{seed}_{arch}_{loss}'
    path=OUT/'by_run'/(name+'.csv')
    if path.exists():return
    start=time.time()
    torch.manual_seed(seed)
    net=build(arch)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0003)
    torch.manual_seed(seed+5999)
    if loss=='CE':q=one
    if loss=='LS10':q=.9*one+.1/6
    assert q.shape==one.shape and torch.isfinite(q).all()
    track=[]
    for j in range(STEPS):
        ix=slice(j*BATCH,(j+1)*BATCH)
        opt.zero_grad(set_to_none=True)
        pred=net(x[ix])
        if loss=='KD05':
            per=-.95*(one[ix]*F.log_softmax(pred,1)).sum(1)-.20*(q[ix]*F.log_softmax(pred/2,1)).sum(1)
        else:
            per=-(q[ix]*F.log_softmax(pred,1)).sum(1)
        value=(per*w[ix]).sum()
        value.backward()
        opt.step()
        scheduler.step()
        track.append(value.detach().item())
        if arch=='FCN' and (j+1)%200==0: print(name,j+1,round(time.time()-start),flush=True)
    net.eval()
    with torch.inference_mode():
        zlogit=torch.cat([net(block) for block in z.split(96)])
    assert torch.isfinite(zlogit).all()
    elapsed=time.time()-start
    s=score(zlogit,e).assign(ds=ds,h=h,seed=seed,arch=arch,loss=loss,
                 params=sum(p.numel() for p in net.parameters()),seconds=elapsed)
    np.savez_compressed(CACHE/(name+'_logits.npz'),logits=zlogit.numpy())
    pd.DataFrame({'last_step':np.arange(50,STEPS+1,50),
          'mean_train_loss':np.reshape(track,(-1,50)).mean(1)}).to_csv(OUT/'detail'/(name+'.csv'),index=False)
    s.to_csv(path,index=False)
    print(name,'done',round(elapsed,1),flush=True)

def run(job):
    ds,h,seed,plans=job
    if all((OUT/'by_run'/f'{ds}_{h}_{seed}_{a}_{b}.csv').exists() for a,ls in plans for b in ls):
        return
    t,e,ix,wt,a,z=stream(ds,h,seed)
    x=normalized(a[:,:3])
    w=torch.from_numpy(wt).float()
    one=F.one_hot(torch.from_numpy(t.y.values[ix]),6).float()
    del a
    for arch,losses in plans:
        for loss in losses:
            q=None
            if loss not in ('CE','LS10'):
                q=torch.from_numpy(np.load(CACHE/f'{ds}_{h}_{seed}_{loss}.npy'))
            fit(ds,h,seed,arch,loss,x,z,e,w,one,q)
def parallel(fn,jobs,n):
    with mp.get_context('fork' if 'fork' in mp.get_all_start_methods() else 'spawn').Pool(n,maxtasksperchild=2) as pool:
        list(pool.imap_unordered(fn,jobs))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    parser.add_argument('--plan',nargs='+',required=True,help='Example base:LS10,CE FCN:LS10')
    args=parser.parse_args()
    p=[(a.split(':')[0],a.split(':')[1].split(',')) for a in args.plan]
    parallel(run,[(ds,h,seed,p) for seed in args.seeds for h in range(4) for ds in SETS],args.workers)
