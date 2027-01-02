"""Refit the last layer only. Neither held J nor held labels enter the replacement head."""
from pilot_inputs import OUT, V, DATA, SEEDS, vt, base, np, pd, torch
from fit_pilot import features
from scipy.optimize import minimize
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits
from validation_20261229.collection_check import LABELS
import sys
sys.path.insert(0,str(V/'transfer_review_20270102'))
from review import quality, weights, metrics


def soft_head(x,q,w):
    x=np.c_[x,np.ones(len(x))]
    def objective(b):
        b=b.reshape(x.shape[1],-1)
        logp=log_softmax(x@b,axis=1)
        loss=-(w[:,None]*q*logp).sum()+(b[:-1]**2).sum()/120
        grad=x.T@(w[:,None]*(np.exp(logp)-q))
        grad[:-1]+=b[:-1]/60
        return loss,grad.ravel()
    out=minimize(objective,np.zeros(x.shape[1]*q.shape[1]),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=1000,gtol=1e-7,ftol=1e-13,maxls=50))
    assert out.success,out.message
    return out.x.reshape(x.shape[1],-1)


def refit(z,query,j,tr,t,q,h,s,ds,d):
    w=weights(t)
    w/=w.sum()
    def scale(a):
        m=w@a[tr]
        sd=np.sqrt(w@((a[tr]-m)**2))
        return m,np.where(sd>1e-8,sd,1)
    m,sd=scale(z)
    jm,js=scale(j)
    x=(z-m)/sd
    y=(j-jm)/js
    groups=t.groupby(['person','y']).indices
    rng=np.random.default_rng([59193,h,s])
    perm=np.arange(len(t))
    for g in groups.values():perm[g]=rng.permutation(g)
    np.testing.assert_array_equal(t[['person','y']].values[perm],t[['person','y']].values)
    def ridge(u):
        a=u[tr].T*w
        return np.linalg.solve(a@u[tr]+.05*np.eye(len(a)),a@y[tr])
    b=ridge(x)
    truth=y[tr]
    train=x[tr]
    test=(query-m)/sd
    pred=test@b
    heads={}
    scores={}
    diagnostic={}
    for kind,extra in [('Refit',None),('Pred',train@b),('Real',truth),('Perm',truth[perm])]:
        beta=soft_head(train if extra is None else np.c_[train,extra],q,w)
        real=beta[:64]
        direct=test@real+beta[-1]
        if extra is not None:
            real=real+b@beta[64:-1]
            direct+=pred@beta[64:-1]
        if kind in ('Refit','Real'):
            diagnostic[kind]=x@real+beta[-1]
            if kind=='Real':
                diagnostic['Measured']=np.c_[x,y]@beta[:-1]+beta[-1]
                diagnostic['Zero']=x@beta[:64]+beta[-1]
                np.testing.assert_allclose(diagnostic[kind]-diagnostic['Measured'],(x@b-y)@beta[64:-1],atol=1e-9)
        raw=real/sd[:,None]
        folded=np.vstack((raw,beta[-1]-m@raw))
        np.testing.assert_allclose(query@raw+folded[-1],direct,atol=1e-10)
        heads[kind]=folded.astype('f')
        scores[kind]=query.astype('f')@heads[kind][:-1]+heads[kind][-1]
        np.testing.assert_allclose(scores[kind],direct,atol=2e-5)
        np.testing.assert_array_equal(scores[kind].argmax(1),direct.argmax(1))
    # Separate diagnostic on paired held people, never used in refitting or scoring the full evaluation set.
    lab=LABELS[ds]
    acts=[lab.index(a) for a in ['walk','up','down','stairs'] if a in lab]
    probe=[]
    for part,u in [('mean',x[:,:32]),('max',x[:,32:]),('both',x)]:
        p=u@ridge(u)
        for person,g in d[~tr].groupby('person'):
            ids=[g.index[g.y==c].to_numpy() for c in acts]
            probe.append([ds,h,s,person,part,*quality(y,p,ids)])
    substitutions=[]
    for person,g in d[~tr].groupby('person'):
        for name,logits in diagnostic.items():
            vals=metrics(g.y.values,logits[g.index].argmax(1),len(lab),acts)
            substitutions.append([ds,h,s,person,name,*vals])
    return heads,scores,probe,substitutions


@torch.inference_mode()
def run(ds,d):
    ev=pd.read_csv(OUT/f'{ds}_ev.csv.gz')
    with np.load(OUT/f'{ds}_data.npz') as data:
        x=torch.from_numpy(data['x']).cuda()
        query=torch.from_numpy(data['query']).cuda()
        j=data['J'].astype(float)
    for h in vt.FOLDS:
        tr=d.fold.to_numpy()!=h
        t=d[tr].reset_index(drop=True)
        held=ev.fold.to_numpy()==h
        assert set(t.person).isdisjoint(ev.person[held])
        for s in SEEDS:
            name=f'{ds}_{h}_{s}'
            target=OUT/f'{name}_heads.npz'
            diagnostic=OUT/f'{name}_paired.csv'
            if diagnostic.exists() and target.exists():continue
            rows=[]
            states=torch.load(OUT/f'{name}.pt',map_location='cpu',weights_only=True)
            with np.load(OUT/f'{name}_inputs.npz') as src:
                q=src['prior'][t.y].astype(float)
                q/=q.sum(1,keepdims=True)
            net=vt.Student('motion',q.shape[1])
            net.aux=torch.nn.Linear(64,5)
            net.cuda().eval()
            result={}
            for tag in ('P6','P6J'):
                net.load_state_dict(states[tag])
                def latent(a):
                    return torch.cat([features(net,u,'both') for u in a.split(512)]).cpu().numpy().astype(float)
                z,ze=latent(x),latent(query[held])
                with np.load(OUT/f'{name}.npz') as old:
                    v=net.head(torch.tensor(ze,dtype=torch.float32,device='cuda')).cpu().numpy()
                    np.testing.assert_allclose(old[tag],v,atol=1e-5)
                coef,logits,probe,extra=refit(z,ze,j,tr,t,q,h,s,ds,d)
                rows.extend([[tag,*r] for r in extra])
                for key in coef:
                    result[tag+'_'+key]=logits[key]
                    result[tag+'_'+key+'_coef']=coef[key]
                result[tag+'_probe']=np.array(probe)
            if target.exists():
                with np.load(target) as saved:
                    for key,a in result.items():np.testing.assert_array_equal(saved[key],a)
            else:
                np.savez_compressed(target,**result)
            pd.DataFrame(rows,columns=['net','ds','fold','seed','person','mode','gait','F1','walk','stairs']).to_csv(diagnostic,index=False)
            print(name,flush=True)


if __name__=='__main__':
    base.setup()
    with threadpool_limits(limits=1):
        for ds in DATA:
            d=pd.read_csv(OUT/f'{ds}_d.csv.gz')
            run(ds,d)


    paired=pd.concat([pd.read_csv(OUT/f'{ds}_{h}_{s}_paired.csv') for ds in DATA for h in vt.FOLDS for s in SEEDS])
    assert len(paired)==94*2*2*4
    paired.groupby(['ds','net','mode'])[['gait','F1','walk','stairs']].mean().to_csv(V/OUT.name/'paired_windows.csv',float_format='%.6f')
