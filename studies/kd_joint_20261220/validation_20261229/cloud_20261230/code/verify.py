"""Archive and verify every NEW model prediction without raw sensor access. Run --collect after fitting."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.special import log_softmax
from transfer import cross_prior
import sys
ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'results'
def test_adapter():
    for k in [5,6]:
        rng=np.random.default_rng(k);y=np.repeat(np.arange(k),np.arange(3,k+3))
        w=rng.random(len(y))+.05
        r=rng.uniform(.1,1,(k,k))*(1-np.eye(k))
        r=r/r.sum(1,keepdims=True)
        b=.1*(1-1/k)
        P=((1-b)*np.eye(k)+b*r)[y]
        Q,meta=cross_prior(y,w,P,P)
        assert np.max(abs(Q['R66']-P))<1.e-7
        assert np.allclose(Q['R00'],.9*np.eye(k)[y]+.1/k)
        assert np.max(abs(w@(Q['R60']-Q['R00'])))/w.sum()<1.e-7
        assert np.max(abs(w@(Q['R06']-Q['R66'])))/w.sum()<1.e-7
        assert np.allclose(Q['R63'],Q['R36'])
        assert np.allclose(Q['E33'],Q['R33'])
def compare(a,b,y):
    l1,l0=[-v[np.arange(len(y)),y] for v in [a,b]]
    p,q=a.argmax(1),b.argmax(1)
    fix=(p==y)&(q!=y);breaking=(p!=y)&(q==y);delta=l1-l0
    regions={'fix':fix,'break':breaking,'both_correct':(p==y)&(q==y),'both_wrong':(p!=y)&(q!=y)}
    assert sum(t.sum() for t in regions.values())==len(y)
    v={k+'_nll':np.mean(m*delta) for k,m in regions.items()}
    assert abs(sum(v.values())-delta.mean())<1e-9
    return {**v,**{k+'_pct':100*m.mean() for k,m in regions.items()},
            'NLL':delta.mean(),'net_acc':100*(fix.mean()-breaking.mean()),
            'same_top1_nll':np.mean((p==q)*delta),'changed_top1_nll':np.mean((p!=q)*delta)}
def run(collect):
    test_adapter()
    S=pd.read_csv(O/'subjects.csv')
    S=S[~S.loss.isin(['CE','LS10','T6D','T3D'])].copy()
    assert len(S)==53*82
    rows=[];nfiles=0;err=[];nwindows=0
    for ds in ['MOT','UCI']:
        archfile=O/f'logits_{ds}.npz'
        if collect:
            data={p.name[:-11]:np.load(p)['logits'] for p in sorted((ROOT/'tmp').glob(ds+'_*_logits.npz'))}
            np.savez_compressed(archfile,**data)
        with np.load(archfile) as z:
            nfiles+=len(z.files)
            for (h,s,arch),t in S[S.ds==ds].groupby(['h','seed','arch']):
                stem=f'{ds}_{h}_{s}'
                ref=np.load(O/'design'/(stem+'_eval.npz'))
                people,y=ref['person'],ref['y']
                if s==7311 and arch=='base':nwindows+=len(y)
                P={}
                for key,v in t.groupby('loss'):
                    logits=z[f'{stem}_{arch}_{key}'].astype(float)
                    assert logits.shape==(len(y),6) and np.isfinite(logits).all()
                    P[key]=lp=log_softmax(logits,axis=1)
                    assert set(people)==set(v.subject)
                    for p in v.itertuples():
                        id=np.flatnonzero(people==p.subject);a=y[id]
                        pred=lp[id].argmax(1)
                        mat=np.bincount(6*a+pred,minlength=36).reshape(6,6)
                        f=200*np.diag(mat)/(mat.sum(0)+mat.sum(1))
                        k2=np.argsort(-lp[id],axis=1,kind='stable')[:,:2]
                        err.append([p.F1-f.mean(),p.NLL+lp[id,a].mean(),p.top2-100*np.any(k2==a[:,None],axis=1).mean(),p.acc-100*(pred==a).mean(),max(abs(f[j]-getattr(p,'F1_'+str(j))) for j in range(6))])
                for k,b in [('R60','R66'),('R66','R06'),('R66','R33'),('R63','E33'),('R66','E36'),('Sync','R66'),('Sync','Phase'),('Sync','Other'),('Tail','EndBN'),('SF','R66'),('TreeCenter','TreeUniform'),('TreeVar','UniformShift'),('TreeVar','TreeCenter'),('UniformShift','TreeUniform'),('TreeVar','TreeUniform'),('PersonRep','Uniform'),('BodySync','BodyR66'),('BodyR66','R66')]:
                    if k not in P:continue
                    for p in np.unique(people):
                        mask=people==p
                        rows.append(dict(contrast=k+'-'+b,ds=ds,seed=s,h=h,arch=arch,subject=p,**compare(P[k][mask],P[b][mask],y[mask])))
    swaps=pd.concat([pd.read_csv(p) for p in (O/'swap').glob('*.csv')])
    assert len(swaps)==32 and swaps.error.max()<1e-9 and swaps.logerror.max()<1e-8
    assert len(err)==4346 and nfiles==848 and nwindows==16611
    err=np.max(np.abs(err),axis=0)
    assert max(err)<1.e-8
    c=pd.DataFrame(rows)
    c.to_csv(O/'flips.csv',index=False)
    c.groupby(['arch','contrast','ds']).mean(numeric_only=True).drop(columns=['seed','h','subject']).reset_index().to_csv(O/'flips_means.csv',index=False)
    df=pd.read_csv(O/'replicas_all.csv')
    q=df.pivot(index=['ds','seed','h'],columns='method',values='rms')
    assert np.max(abs(q.PersonRep-q.Uniform))<1.e-10 and np.max(abs(q.TreeVar-q.TreeUniform))<1.e-10
    assert np.max(df[df.method!='TreeVar'].maxTV)<1.e-8
    g=pd.read_csv(O/'entropy_all.csv')
    assert len(g)==32 and g.err.max()<1.e-9 and g.dsterr.max()<1.e-9
    d=pd.read_csv(O/'design_all.csv')
    assert len(d)==144 and max(d.rowerror.max(),d.colerror.max(),d.logerror.max())<1.e-9
    m=pd.read_csv(O/'contrasts.csv')
    M=m[m.ds=='equal'].set_index(['arch','contrast'])
    for a in ['base','wide']:
        R=M.loc[a]
        for metric in ['F1','NLL','top2']:
            r=R[metric]
            if a=='base':assert abs(r['TreeVar-TreeUniform']-r.swap_center-r.swap_window)<1.e-9
            assert abs(r['R66-R33']-r['margin_3to6']-r['entropy_3to6']-r['shape_3to6'])<1.e-9
    out=f'New score outputs = {nfiles} (32 BN-only controls, 816 student training jobs including 32 endpoint replays).\nHeld-out windows = {nwindows}. New subject-seed rows = 4346.\nMax absolute F1, NLL, Top2, accuracy and per-class errors = {err}.\nIPF, conditional entropy, reference reconstruction, marginal and norm constraints, additive attribution, 5/6-class adapter and disjoint row counts passed.\n'
    print(out)
    (O/'checks.txt').write_text(out,encoding='utf-8')
if __name__=='__main__':run('--collect' in sys.argv)

