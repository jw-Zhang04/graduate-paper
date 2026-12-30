
from pathlib import Path
import io,zipfile,hashlib,json
import numpy as np,pandas as pd
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parent
SRC=Path(r'C:\Users\ASUS\Downloads\HAR_Intervention_1f00449d.zip')
SEEDS=(36101,36102)
DS=('AICOS','MOT','WISDM','KU')
def sha(b):return hashlib.sha256(b).hexdigest()
def run():
    rows=[]; receipts=[]; check=0; delta=0.
    with zipfile.ZipFile(SRC) as z:
        def read(name):
            b=z.read('investigation/results/runs/'+name)
            receipts.append((name,sha(b))); return np.load(io.BytesIO(b),allow_pickle=False)
        for ds in DS:
            for h in (1,2,3):
                d=read(f'{ds}_{h}.npz');y=d['y'];p=d['subject'];k=d['P3'].shape[0]
                assert set(np.unique(y))==set(range(k))
                for seed in SEEDS:
                    x=read(f'{ds}_{h}_{seed}_P3.npz')['logits']
                    assert len(x)==len(y) and np.isfinite(x).all()
                    assert np.all((np.sort(x,axis=1)[:,1:]-np.sort(x,axis=1)[:,:-1])>0)
                    w=x.copy();w[np.arange(len(y)),y]=-np.inf
                    rival=w.argmax(1)
                    # Historical source OOF logits only: never used to construct new training targets.
                    groups=[('person_action',np.flatnonzero((p==u)&(y==a)),u,a) for u in np.unique(p) for a in range(k)]
                    groups += [('fold_action',np.flatnonzero(y==a),-1,a) for a in range(k)]
                    for scope,ii,u,a in groups:
                        assert len(ii)>0
                        js=np.array([j for j in range(k) if j!=a])
                        f=np.array([(rival[ii]==j).mean() for j in js])
                        for arm in ('P3','P6'):
                            rho=d[arm][a,js];rho=rho/rho.sum()
                            baseline=float(f@rho)
                            bound=max(0.,float((f+rho-1).max()))
                            upper=baseline-bound
                            assert upper>=-1e-12
                            if check<80 or (len(rows)%53==0):
                                m=k-1; A=np.zeros((2*m,m*m))
                                for j in range(m):
                                    A[j,j*m:(j+1)*m]=1
                                    A[m+j,j::m]=1
                                lp=linprog(np.eye(m).ravel(), A_eq=A,b_eq=np.r_[f,rho], bounds=(0,None),method='highs')
                                assert lp.success
                                delta=max(delta,abs(lp.fun-bound));check+=1
                                assert abs(lp.fun-bound)<1e-8
                            rows.append(dict(ds=ds,fold=h,seed=seed,scope=scope,person=int(u),action=a,prior=arm,windows=len(ii),unique_rivals=int((f>0).sum()),dominant_rival_share=f.max(),rival_mass_baseline=baseline,rival_mass_floor=bound,maximum_reduction=upper,relative_reducible=upper/baseline if baseline>0 else np.nan))
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/'group_capacity.csv',index=False)
    # Equal action within person, equal person within library, equal seed. For fold scope only, equal fold/action.
    met=['unique_rivals','dominant_rival_share','rival_mass_baseline','rival_mass_floor','maximum_reduction','relative_reducible']
    frame['single_rival']=(frame.unique_rivals==1).astype(float)
    frame['irreducible']=(frame.maximum_reduction<1e-10).astype(float)
    frame['low_capacity']=(frame.relative_reducible<.10).astype(float)
    met+=['single_rival','irreducible','low_capacity']
    a=frame[frame.scope=='person_action'].groupby(['ds','person','prior','seed'])[met].mean().groupby(['ds','prior','seed'])[met].mean().groupby(['ds','prior'])[met].mean()
    b=frame[frame.scope=='fold_action'].groupby(['ds','fold','prior','seed'])[met].mean().groupby(['ds','prior','seed'])[met].mean().groupby(['ds','prior'])[met].mean()
    s=pd.concat({'person_action':a,'fold_action':b},names=['scope']).reset_index()
    s.to_csv(ROOT/'capacity_summary.csv',index=False)
    pd.DataFrame(sorted(set(receipts)),columns=['member_basename','sha256']).to_csv(ROOT/'source_receipt.csv',index=False)
    (ROOT/'audit_receipt.json').write_text(json.dumps(dict(zip_sha256=sha(SRC.read_bytes()),rows=len(frame),lp_checks=check,max_lp_error=delta,source_members=len(set(receipts)),source_folds=[1,2,3],historical_source_oof_only=True),indent=2),encoding='utf-8')
    print(s.to_string(index=False,float_format=lambda v:f'{v:.4f}'));print('LP checks',check,'max err',delta)
if __name__=='__main__':run()

