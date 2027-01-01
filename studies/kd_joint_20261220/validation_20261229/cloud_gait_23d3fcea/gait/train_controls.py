"""Exact same CE optimizer, order and augmentations as the archived pilot. Source 1,2,3 only."""
from common import *
import time
STEPS,BATCH=450,48
def stream(t,a,h,seed,k):
    cells=t.groupby(['person','y']).ngroup().values
    rng=np.random.default_rng([seed,h]);n=STEPS*BATCH
    ii=np.concatenate([rng.permutation(len(t)) for _ in range(1+n//len(t))])[:n]
    gid=cells[ii];y=t.y.values[ii]
    wt=1/np.bincount(gid)[gid];wt*=STEPS/wt.sum()
    np.testing.assert_allclose(np.bincount(y,wt)/STEPS,1/k)
    torch.manual_seed(seed*10+h)
    xb=torch.cat([augment(a[i]) for i in np.array_split(ii,30)])
    return ii,y,wt,xb
def train(ds,h,seed,k,xb,wt,ev,arm,lab):
    f=stem(ds,h,seed,arm)
    assert lab.min()>-1e-10 and abs(lab.sum(1)-1).max()<1e-8
    torch.manual_seed(seed)
    net=Student('motion',k,width=1)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0003)
    Y=torch.tensor(lab,dtype=torch.float32);w=torch.tensor(wt,dtype=torch.float32)
    torch.manual_seed(seed+5999)
    curve=[]
    for j in range(STEPS):
        b=slice(j*BATCH,(j+1)*BATCH)
        opt.zero_grad(set_to_none=True)
        l=-((Y[b]*net(xb[b]).log_softmax(1)).sum(1)*w[b]).sum()
        l.backward();opt.step();sch.step()
        curve.append(float(l.detach()))
    net.eval()
    with torch.no_grad(): z=forward(net,ev)
    assert np.isfinite(z).all()
    replay=np.nan
    if arm=='P3':
        replay=float(abs(z-np.load(f.with_suffix('.npz'))['logits']).max())
        print('P3 replay',ds,h,seed,replay,flush=True)
        if replay<1e-5:return [ds,h,seed,arm,replay,len(curve),curve[-1]]
        f=stem(ds,h,seed,'P3replay')
    assert f.parent==M
    torch.save(net.state_dict(),f.with_suffix('.pt'))
    np.savez_compressed(f.with_suffix('.npz'),logits=z,loss=curve)
    return [ds,h,seed,arm,replay,len(curve),curve[-1]]
def run(key):
    ds,h=key;k,t,u,a,ev,design=inputs(ds,h)
    B=.1*(1-1/k)
    out=[]
    for seed in SEEDS:
        ii,y,wt,xb=stream(t,a,h,seed,k)
        one=np.eye(k)[y]
        arms={'P3':(1-B)*one+B*design['P3'][y],'CE':one,'LS10':.9*one+.1/k}
        for arm,lab in arms.items():
            out.append(train(ds,h,seed,k,xb,wt,ev,arm,lab))
    print('done',ds,h,flush=True)
    return out
if __name__=='__main__':
    result=parallel(run,[(d,h) for d in DS for h in FOLDS])
    pd.DataFrame(sum(result,[]),columns=['ds','h','seed','arm','P3_replay_max_error','steps','lastloss']).to_csv(D/'control_training.csv',index=False)
