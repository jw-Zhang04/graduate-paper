"""Counterfactual readout on fixed features, exploratory. Separates head-target and encoder terms for the ridge probe only."""
from readout import *
sys.path.insert(0,str(ROOT/'base_ce'))
import torch
from model import Student
torch.set_num_threads(1)
@torch.no_grad()
def features(path,k,raw,ev,z):
    net=Student('motion',k,width=1).eval()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    buf=[]
    hook=net.head.register_forward_pre_hook(lambda m,args:buf.append(args[0].numpy().copy()))
    check=torch.cat([net(v) for v in raw.split(128)]).numpy()[ev]
    hook.remove()
    assert np.max(abs(check-z))<2e-4
    return np.concatenate(buf).astype(float)
def solve(X,w,y,k,reg):
    # centering by weighted TRAIN mean. Ridge regularization is proportional to the mean covariance eigenvalue.
    mu=w@X
    A=X-mu
    C=(A.T*w)@A
    target=np.eye(k)[y]
    coef=np.linalg.solve(C+reg*np.trace(C)/len(C)*np.eye(len(C)),(A.T*w)@target)
    return mu,coef,w@target
def collect():
    path=OUT/'probe';path.mkdir(exist_ok=True)
    for ds in FILES:
        available=[h for h in (1,2,3) if (runs/f'{ds}_{h}.csv').exists()]
        if not available:continue
        t,x=get(ds);k=t.y.nunique();B=.1*(1-1/k)
        raw=torch.tensor(x[:,:,:3]).transpose(1,2).contiguous()
        raw/=raw.square().mean((1,2),keepdim=True).sqrt()
        for h in available:
            s=f'{ds}_{h}';r=np.load(runs/(s+'.npz'));ev=t.fold.values==h
            assert np.array_equal(r['eval_idx'],t.row.values[ev])
            tr=t[~ev];g=tr.groupby(['person','y']).ngroup().values
            wt=1/np.bincount(g)[g];wt/=wt.sum()
            for seed in seeds:
                target=path/(s+f'_{seed}.npz')
                if target.exists() or not (runs/(s+f'_{seed}_M6.npz')).exists():continue
                pack={}
                for arm in ['Plus','Minus','P6','P3','M6','M3']:
                    stem=runs/(s+f'_{seed}_{arm}')
                    z=np.load(stem.with_suffix('.npz'))['logits']
                    X=features(stem.with_suffix('.pt'),k,raw,ev,z)
                    for reg in [.1,.01,1.]:
                        mu,coef,inter=solve(X[~ev],wt,tr.y.values,k,reg)
                        F=(X[ev]-mu)@coef+inter
                        assert abs(F.sum(1)-1).max()<1e-8
                        pack[arm+str(reg)]=F
                np.savez_compressed(target,**pack)
                print('probe',s,seed,flush=True)
def evaluate():
    rows=[]
    for f in sorted((OUT/'probe').glob('*.npz')):
        ds,hs,ss=f.stem.split('_');h=int(hs);seed=int(ss)
        r=np.load(runs/f'{ds}_{h}.npz');d=np.load(f);k=r['P6'].shape[1];B=.1*(1-1/k)
        y=r['y'];u=r['subject']
        info=pd.read_csv(runs/f'{ds}_{h}.csv').iloc[0]
        i,j,a,b=[int(info[n]) for n in 'ijab']
        for reg in [.1,.01,1.]:
            for plus,minus in [('Plus','Minus'),('P6','P3'),('M6','M3')]:
                F,G=[d[arm+str(reg)] for arm in (plus,minus)]
                for person in np.unique(u):
                    sel=u==person;yy=y[sel];xp=F[sel];xm=G[sel]
                    def A(z):
                        v=z[:,a]-z[:,b]
                        return auc(v[yy==i],v[yy==j])
                    def H(z):return Hlog(z,yy,i,j,a,b)
                    def score(z):return stat(z,yy)['F1']
                    record=dict(ds=ds,h=h,person=person,seed=seed,reg=reg,contrast=plus+'-'+minus,
                                blind_H=H(xp)-H(xm),blind_AUC=A(xp)-A(xm),blind_F1=score(xp)-score(xm))
                    if plus!='M6':
                        P,Q=[(1-B)*np.eye(k)+B*r[arm] for arm in [plus,minus]]
                        for metric,fn in [('H',H),('auc',A),('F1',score)]:
                            pp,pm,mp,mm=[fn(z) for z in [xp@P,xp@Q,xm@P,xm@Q]]
                            tot=pp-mm;feature=.5*((pp-mp)+(pm-mm));head=.5*((pp-pm)+(mp-mm))
                            assert abs(tot-feature-head)<1e-9
                            record.update({metric+'_total':tot,metric+'_feature':feature,metric+'_target':head,metric+'_interaction':pp-pm-mp+mm})
                        # Exact conditional-class smoothing factorization for a linear smoother
                        assert abs(record['H_feature']-H((xp-xm)@((P+Q)/2)))<1e-9
                        assert abs(record['H_target']-H((xp+xm)@((P-Q)/2)))<1e-9
                    rows.append(record)
    if not rows:return
    a=pd.DataFrame(rows);a.to_csv(OUT/'probe_rows.csv',index=False)
    cols=list(a.columns[6:])
    by=a.groupby(['ds','reg','contrast'],as_index=False)[cols].mean()
    mainavg=by[by.ds.isin(main)].groupby(['reg','contrast'],as_index=False)[cols].mean().assign(ds='main')
    pd.concat([by,mainavg]).to_csv(OUT/'probe_summary.csv',index=False)
    print(mainavg[['reg','contrast','blind_H','blind_AUC','blind_F1','auc_total','auc_feature','auc_target']].round(4).to_string(index=False))
if __name__=='__main__':collect();evaluate()
