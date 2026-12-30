"""Train-time temporal head and fixed-tail averaging. Development only."""
from run_ipf import *
import copy
from torch.optim.swa_utils import AveragedModel
def shape(signal):
    # Last activation j is centered at sample 8*j. Use eleven nearby samples.
    E=F.avg_pool1d(signal.square().sum(1,keepdim=True),11,8,5,count_include_pad=False)[:,0]
    z=torch.log1p(E/E.mean(1,keepdim=True).clamp_min(1e-12))
    return F.normalize(z-z.mean(1,keepdim=True),dim=1)*np.sqrt(z.shape[1])
def targets_time(ds,h,seed,t,ix,a):
    # No test signals, no held-out IDs. Paired rotation and time warp were applied to a.
    gyro=shape(a[:,3:])
    acc=shape(F.pad(a[:,:3].diff(dim=2),(1,0)))
    rng=np.random.default_rng([seed,h,404])
    n,L=gyro.shape
    offs=rng.integers(1,L,size=(n,1))
    shift=gyro[torch.arange(n)[:,None],torch.from_numpy((np.arange(L)-offs)%L)]
    # Derangement of presentations within person and class, no self-pairs even across augmentation rounds.
    groups=t.groupby(['person','y']).ngroup().values[ix]
    pair=np.empty(n,int)
    for j in np.unique(groups):
        p=np.flatnonzero(groups==j)
        p=p[np.lexsort((rng.random(len(p)),ix[p]))]
        # permute blocks (original IDs) in contiguous order to scatter their times.
        blocks=np.split(p,np.flatnonzero(np.diff(ix[p]))+1)
        rng.shuffle(blocks)
        p=np.concatenate(blocks)
        pair[p]=np.roll(p,len(p)//2)
    assert np.all(ix[pair]!=ix) and np.all(groups[pair]==groups)
    y=t.y.values[ix]
    mask=torch.tensor(y<(4 if ds=='MOT' else 3),dtype=torch.float32)
    return dict(Sync=gyro,Shift=shift,Other=gyro[pair],Acc=acc),mask

def feats(net,x):
    delta=F.pad(x.diff(dim=2).norm(dim=1,keepdim=True),(1,0))
    return net.conv(torch.cat([x,x.norm(dim=1,keepdim=True),delta],dim=1))
def aux(temporal,b):
    v=temporal(b)[:,0]
    return v-v.mean(1,keepdim=True)

def export(ds,h,seed,arch,loss,net,z,e,seconds,temporal=None):
    name=f'{ds}_{h}_{seed}_{arch}_{loss}'
    net.eval()
    with torch.inference_mode():
        preds=torch.cat([net(batch) for batch in z.split(96)])
        assert torch.isfinite(preds).all()
        s=score(preds,e)
        content={'logits':preds.numpy()}
        if temporal is not None:
            # Additional *diagnostic* targets from held-out recordings after all training.
            # No gyro, labels, or other subjects enter the deployed student.
            temporal.eval()
            d,raw,ev=dataset(ds)
            ids=ev[d.fold.values[ev]==h]
            assert np.array_equal(e[['person','y']].values,d.iloc[ids][['person','y']].values)
            G=shape(torch.from_numpy(raw[ids,:,3:].transpose(0,2,1).copy()))
            pred=torch.cat([aux(temporal,feats(net,b)) for b in z.split(96)])
            c=F.cosine_similarity(pred,G).numpy()
            sse=(pred-G).square().mean(1).numpy()
            cutoff=4 if ds=='MOT' else 3
            items=[]
            for p,loc in e[e.y<cutoff].groupby('person').groups.items():
                items.append(dict(subject=p,gyro_cos=c[loc].mean(),gyro_q2=1-sse[loc].mean(),n_dyn=len(loc)))
            s=s.merge(pd.DataFrame(items),on='subject')
        np.savez_compressed(CACHE/(name+'_logits.npz'),**content)
        s.assign(ds=ds,h=h,seed=seed,arch=arch,loss=loss,params=sum(p.numel() for p in net.parameters()),seconds=seconds).to_csv(OUT/'by_run'/(name+'.csv'),index=False)
    print(name,round(seconds,1),flush=True)
def refresh(net,x):
    # identical 32 spaced training batches, no held-out normalization
    mods=[m for m in net.modules() if isinstance(m,nn.BatchNorm1d)]
    for m in mods:m.reset_running_stats();m.momentum=None
    net.train()
    with torch.no_grad():
        for j in np.linspace(0,STEPS-1,32).round().astype(int):
            feats(net,x[j*BATCH:(j+1)*BATCH])
    net.eval()

def train_aux(ds,h,seed,arch,loss,x,z,e,w,q,target_time,mask):
    name=f'{ds}_{h}_{seed}_{arch}_{loss}'
    skip=OUT/'by_run'/(name+'.csv')
    if skip.exists():return
    start=time.time()
    torch.manual_seed(seed)
    net=build(arch)
    tail=loss=='Tail'
    if tail:
        avg=AveragedModel(net)
        params=list(net.parameters())
    else:
        temporal=nn.Conv1d(net.head.in_features//2,1,1,bias=False)
        params=[*net.parameters(),*temporal.parameters()]
    opt=torch.optim.AdamW(params,lr=.003,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.0003)
    torch.manual_seed(seed+5999)
    history=[]
    for j in range(STEPS):
        sub=slice(j*BATCH,(j+1)*BATCH)
        opt.zero_grad(set_to_none=True)
        if tail:
            logits=net(x[sub])
            aux_loss=0.
        else:
            b=feats(net,x[sub])
            logits=net.head(net.drop(torch.cat([b.mean(2),b.amax(2)],dim=1)))
            err=(aux(temporal,b)-target_time[loss][sub]).square().mean(1)
            aux_loss=(err*mask[sub]*w[sub]).sum()
        ce=(-(q[sub]*F.log_softmax(logits,1)).sum(1)*w[sub]).sum()
        value=ce+.05*aux_loss
        value.backward();opt.step();scheduler.step()
        if tail and j>=400:avg.update_parameters(net)
        history.append([ce.item(),float(aux_loss.detach()) if not tail else 0.,value.item()])
    table=pd.DataFrame(np.array(history).reshape(12,50,3).mean(1),columns=['CE','aux','mean_train_loss'])
    table['last_step']=np.arange(50,601,50)
    table.to_csv(OUT/'detail'/(name+'.csv'),index=False)
    if tail:
        assert int(avg.n_averaged)==200
        # Check the non-averaged endpoint against the IPF run before touching BN.
        net.eval()
        with torch.inference_mode():
            final=torch.cat([net(block) for block in z.split(96)]).numpy()
            endpoint=np.load(CACHE/f'{ds}_{h}_{seed}_{arch}_R66_logits.npz')['logits']
            assert np.array_equal(final,endpoint)
        for k,v in [('EndBN',net),('Tail',avg.module)]:
            refresh(v,x)
            export(ds,h,seed,arch,k,v,z,e,time.time()-start)
    else:export(ds,h,seed,arch,loss,net,z,e,time.time()-start,temporal)
def run_time(job):
    ds,h,seed,arches=job
    t,e,ix,wt,a,z=stream(ds,h,seed)
    x=normalized(a[:,:3])
    q=torch.from_numpy(target(centers(ds,h,seed)['6'],t.y.values[ix]))
    w=torch.tensor(wt,dtype=torch.float32)
    ts,mask=targets_time(ds,h,seed,t,ix,a)
    del a
    chk=[]
    for k,v in ts.items():
        chk.append(dict(ds=ds,h=h,seed=seed,arm=k,dyn=(mask*w).sum().item()/STEPS,m2=((mask*w)*v.square().mean(1)).sum().item()/(mask*w).sum().item(),sync_cos=(mask*w*F.cosine_similarity(v,ts['Sync'])).sum().item()/(mask*w).sum().item()))
    pd.DataFrame(chk).to_csv(OUT/'trace'/f'{ds}_{h}_{seed}.csv',index=False)
    for arch in arches:
        for loss in ['Sync','Shift','Other','Acc','Tail']:
            train_aux(ds,h,seed,arch,loss,x,z,e,w,q,ts,mask)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--arches',nargs='+',default=['base','wide'])
    args=p.parse_args()
    parallel(run_time,[(d,h,s,args.arches) for s,h,d in product(SEEDS,range(4),SETS)],args.workers)

