"""Matched local changes to accelerometer signals. Never differentiate through a CNN."""
from check import (V,D,R, Student, PAIRS,LABELS,feat,direction,weights,report,
                   np,pd,torch,io,os,zipfile,Path)
os.environ['HAR_REPO']=str(V.parents[2])
import paired_prepare as pp
from contextlib import ExitStack
def norm(x):
    return x.norm(dim=(1,2),keepdim=True)

def stimuli(x,ds,w):
    x=x.double().requires_grad_()
    v=feat(x,ds)@torch.as_tensor(w)
    grad=torch.autograd.grad(v.sum(),x)[0]
    x=x.detach()
    mu=x.mean(2,keepdim=True)
    amp=norm(x-mu)
    u=(x-mu)/amp
    def unit(g):
        g=g-g.mean(2,keepdim=True)
        g=g-u*(u*g).sum((1,2),keepdim=True)
        return g/norm(g)
    g=unit(grad)
    sham=unit(g.roll(25,2))
    xs=[x]
    for scale in (.05,.025):
        for vec in (g,sham):
            for sign in (1,-1):
                z=mu+amp*(u+sign*scale*vec)/(1+scale**2)**.5
                torch.testing.assert_close(z.mean(2),mu.squeeze(2))
                torch.testing.assert_close(norm(z-mu),amp)
                xs.append(z)
    z=torch.stack(xs)
    val=(feat(z.flatten(0,1),ds)@torch.as_tensor(w)).reshape(len(xs),-1)
    return z.float(),val.numpy()

def run():
    rows=[]
    replay=[]
    home=Path.home()/'Downloads'
    with ExitStack() as stack:
        old,new=[stack.enter_context(zipfile.ZipFile(home/('HAR_'+s+'.zip'))) for s in ('Intervention_1f00449d','Gait_23d3fcea')]
        def read(z,path):return io.BytesIO(z.read(path))
        for ds,pairs in PAIRS.items():
            t,raw=pp.read(ds)
            assert pp.LABELS[ds].split()==LABELS[ds]
            x=torch.tensor(raw[:,:,:3]).transpose(1,2).contiguous()
            x/=x.square().mean((1,2),keepdim=True).sqrt()
            fx=feat(x.double(),ds).numpy()
            if ds=='AICOS':np.testing.assert_allclose(feat(x.double().flip(2),ds),-fx,atol=1e-8)
            for h in (1,2,3):
                root='investigation/results/runs/'
                te=(t.fold==h).to_numpy()
                sub=t[te]
                with np.load(read(old,root+f'{ds}_{h}.npz')) as f:
                    for key,col in [('eval_idx','row'),('y','y'),('subject','person')]:
                        np.testing.assert_array_equal(sub[col],f[key])
                    np.testing.assert_array_equal(t.row[~te],f['train_idx'])
                assert set(t.person[~te]).isdisjoint(sub.person)
                jobs=[]
                for first,second in pairs:
                    a,b=[LABELS[ds].index(l) for l in (first,second)]
                    mask=sub.y.isin([a,b]).to_numpy()
                    waves,signals=stimuli(x[te][mask],ds,direction(ds,fx,t,a,b,h))
                    jobs.append((first+'_'+second,a,b,mask,waves,signals))
                for seed in (36101,36102):
                    for arm in ['CE','LS10','P3','P6','S3a','S6a']:
                        arch,folder=(old,root) if arm.startswith('P') else (new,'gait/new_models/')
                        stem=folder+f'{ds}_{h}_{seed}_{arm}'
                        net=Student('motion',6).eval()
                        net.load_state_dict(torch.load(read(arch,stem+'.pt'),map_location='cpu',weights_only=True))
                        @torch.inference_mode()
                        def predict(u):
                            return torch.cat([net(q) for q in u.split(192)]).numpy()
                        orig=predict(x[te])
                        with np.load(read(arch,stem+'.npz')) as f:stored=f['logits']
                        err=np.max(np.abs(orig-stored))
                        flips=(orig.argmax(1)!=stored.argmax(1)).sum()
                        assert err<1e-3 and flips==0,(ds,h,arm,err,flips)
                        replay.append(dict(ds=ds,fold=h,seed=seed,arm=arm,n=len(sub),max_error=err,flips=flips))
                        for pair,a,b,mask,waves,sig in jobs:
                            z=predict(waves.flatten(0,1)).reshape(len(waves),-1,6)
                            np.testing.assert_allclose(z[0],orig[mask],atol=1e-4)
                            margins=z[:,:,a]-z[:,:,b]
                            pred=z.argmax(2)
                            for person,idx in sub[mask].groupby('person').indices.items():
                                y=sub.y.values[mask][idx]
                                w=weights(np.full(len(y),person),y)
                                # Positive means tilted toward the first action. Scale by natural same-person margin SD.
                                m=margins[:,idx]
                                sd=np.sqrt(w@(m[0]-w@m[0])**2)
                                for start,tag in [(1,'5pct'),(5,'2.5pct')]:
                                    def diff(v):return (v[start]-v[start+1])-(v[start+2]-v[start+3])
                                    votes=(pred[:,idx]==a).astype(float)-(pred[:,idx]==b).astype(float)
                                    align=(np.sign(m[start]-m[start+1])-np.sign(m[start+2]-m[start+3]))*.5
                                    s=sig[:,idx]
                                    calls=pred[:,idx]
                                    ok=calls[0]==y
                                    challenge=np.where(y==a,calls[start+1],calls[start])
                                    null=np.where(y==a,calls[start+3],calls[start+2])
                                    vals=dict(n=len(idx),response=w@diff(m)/sd,
                                        direct=w@(m[start]-m[start+1])/sd,sham=w@(m[start+2]-m[start+3])/sd,
                                        align=100*w@align,toward=50*w@diff(votes),
                                        cue_increases=100*w@(s[start]>s[start+1]),recall=100*w@ok,
                                        adverse_loss=100*w@((null==y).astype(float)-(challenge==y)))
                                    rows.append(dict(tag=tag,ds=ds,pair=pair,fold=h,person=person,seed=seed,
                                            arm={'P3':'Prior3','P6':'Prior6'}.get(arm,arm),**vals))
                print(ds,h,len(rows),flush=True)
    pd.DataFrame(replay).to_csv(D/'replay.csv',index=False)
    report(rows,'local')
if __name__=='__main__':run()
