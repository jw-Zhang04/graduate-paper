"""Source integrity and evaluation-only duplicate sensitivity. Run last."""
from readout import *
import hashlib
def hashes():
    rows=[]
    for ds,fn in FILES.items():
        with (DATA/fn).open('rb') as f:
            sha=hashlib.file_digest(f,'sha256').hexdigest()
        rows.append([ds,fn,(DATA/fn).stat().st_size,sha])
    pd.DataFrame(rows,columns=['ds','name','size','sha256']).to_csv(OUT/'release.csv',index=False)
def dup():
    report=[];sens=[]
    for ds in FILES:
        t,x=get(ds)
        for a,c in [('acc',x[:,:,:3]),('gyro',x[:,:,3:]),('both',x)]:
            cp=np.ascontiguousarray(c).reshape(len(c),-1)
            u=np.unique(cp.view('V'+str(cp.shape[1]*cp.itemsize)).ravel(),return_inverse=True)[1]
            v=t.assign(uid=u)
            g=v.groupby('uid')
            report.append(dict(ds=ds,signal=a,n=len(v),people=t.person.nunique(),duplicates=len(v)-v.uid.nunique(),
                cross_person=(g.person.nunique()>1).sum(),cross_class=(g.y.nunique()>1).sum(),max_repeat=g.size().max()))
            if a!='both' or not v.uid.duplicated().any():continue
            repeated=v[v.uid.duplicated(False)]
            if ds=='MOT':
                meta=pd.read_csv(ROOT/'selection/results/MOT/train.csv.gz').iloc[repeated.row].copy()
                assert set(meta.trial)=={5,13} and set(meta.person)=={1} and set(meta.y)=={5}
                with ZipFile(DATA/FILES['MOT']) as z:
                    d,e=[z.read(f'A_DeviceMotion_data/sit_{s}/sub_1.csv') for s in (5,13)]
                    assert d==e
                    print('MOT identical trial 5,13 subject 1, bytes',len(d))
            for h in repeated.fold.unique():
                stem=f'{ds}_{h}';u=v[v.fold==h];d=np.load(runs/(stem+'.npz'))
                assert np.array_equal(u.row,d['eval_idx'])
                keep=~u.uid.duplicated().values
                assert u.person.nunique()==u[keep].person.nunique()
                row=pd.read_csv(runs/(stem+'.csv')).iloc[0]
                args=[int(row[c]) for c in 'ijab']
                for pid in repeated[repeated.fold==h].person.unique():
                    for seed in seeds:
                        zz={k:np.load(runs/f'{stem}_{seed}_{k}.npz')['logits'].astype(float) for k in ['P3','P6','M3','M6','Plus','Minus']}
                        for a,b in contrasts:
                            changes=[]
                            for flt in [np.ones(len(u),bool),keep]:
                                ix=(u.person.values==pid)&flt;yy=u.y.values[ix]
                                calc=lambda z:dict(**stat(z[ix],yy),**hscore(z[ix],yy,*args))
                                changes.append(difference(calc(zz[a]),calc(zz[b])))
                            for metric in ('F1','H','auc','NLL','acc'):
                                full,sub=[z[metric] for z in changes]
                                sens.append(dict(ds=ds,h=h,person=pid,seed=seed,contrast=a+'-'+b,metric=metric,
                                     complete=full,dedup=sub,change_ds=(sub-full)/t.person.nunique(),
                                     change_main=(sub-full)/t.person.nunique()/3))
    print(pd.DataFrame(report).query('signal=="both"'))
    pd.DataFrame(report).to_csv(OUT/'input_repeats.csv',index=False)
    s=pd.DataFrame(sens);s.to_csv(OUT/'dedup_person.csv',index=False)
    s.groupby(['ds','contrast','metric'])[['change_ds','change_main']].mean().to_csv(OUT/'dedup_sensitivity.csv')
def training():
    d=pd.read_csv(OUT/'designs.csv');assert len(d)==12 and d.feasible.all()
    losses=[];check=[]
    for ds in FILES:
        for h in (1,2,3):
            s=f'{ds}_{h}';design=np.load(runs/(s+'.npz'));P,Q=design['Plus'],design['Minus']
            k=len(P);pi=design['pi'];B=.1*(1-1/k)
            assert np.max(abs(np.sort(P)-np.sort(Q)))<1e-10 and np.max(abs(pi@(P-Q)))<1e-10
            assert not set(design['train_idx'])&set(design['eval_idx'])
            # Theoretical coefficient under the different parameterizations
            y=design['y'];u=design['subject']
            for seed in seeds:
                for a in ['P3','P6','M3','M6','Plus','Minus']:
                    path=runs/f'{s}_{seed}_{a}.npz'
                    assert path.with_suffix('.pt').is_file()
                    w=np.load(path)
                    assert w['logits'].shape==(len(y),k) and len(w['loss'])==450
                    assert np.isfinite(w['loss']).all() and np.isfinite(w['logits']).all()
                    losses.append([ds,h,seed,a,len(y),w['loss'][:30].mean(),w['loss'][-30:].mean()])
                # Self-contained exact upper bound on frozen classification head objective gap stored in frozen_optimization.csv
                assert (OUT/'probe'/f'{s}_{seed}.npz').is_file() and (OUT/'frozen'/f'{s}_{seed}.npz').is_file()
    assert len(losses)==144
    pd.DataFrame(losses,columns='ds h seed arm n avg_first30 avg_last30'.split()).to_csv(OUT/'loss_check.csv',index=False)
    assert len(pd.read_csv(OUT/'person_level.csv'))==83*6*2
    assert len(pd.read_csv(OUT/'frozen_optimization.csv'))==48
    assert len(pd.read_csv(OUT/'probe_rows.csv'))==83*9*2
    assert len(pd.read_csv(OUT/'shadow.csv'))==83*2
    print('verified 144 model endpoints, 48 frozen fits, paired contrasts')
if __name__=='__main__':hashes();dup();training()
