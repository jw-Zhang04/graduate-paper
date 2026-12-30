"""Reviewer-only post-hoc sensitivities; no training or external evaluation.
From the thesis root: .venv/Scripts/python -B <this script> <exact OAID zip>
Writes only new derived tables inside the dedicated reviewer analysis directory.
"""
from io import BytesIO
from pathlib import Path
import hashlib, json, zipfile, sys
import numpy as np
import pandas as pd
ORIGIN = Path(__file__).resolve().parent
EXPECTED_SHA = 'cf83ff978538eb9bb11de1fead99e7c57958d959c7e38dfd9944169563f4a2f8'
SEEDS=(9101,9102,9103,9201,9202,9203)
ARMS=('CE','LS10','KD6','DoseKD3','DoseKD6','AuxRaw','OAID','AuxShuffle','AuxPhysics','Aux3')
REPS=20000
def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def f1(y,z):
    assert y.size and z.shape==(len(y),6) and np.isfinite(z).all()
    c=np.bincount(6*y+z.argmax(1),minlength=36).reshape(6,6)
    assert (c.sum(1)>0).all()
    return np.mean(200*np.diag(c)/(c.sum(0)+c.sum(1)))
def collect(path,root):
    raw=[]; strong=[]; audit=[]; expected={'UCI':(17,5902),'MOT':(24,10709)}
    h=digest(path); assert h==EXPECTED_SHA
    with zipfile.ZipFile(path) as z:
        for ds,(n,nperswindows) in expected.items():
            index={}
            for fold in range(4):
                for seed in SEEDS:
                    tag=f'{seed}_{fold}'; group=f'mechanism_method_research/results/{ds}_h{fold}_s{seed}'
                    blob=z.read(group+'.npz')
                    with np.load(BytesIO(blob),allow_pickle=False) as d:
                        y,p,row=(d[k] for k in ('y','person','row'))
                        assert np.unique(d['fold']).tolist()==[fold] and len(np.unique(row))==len(row)
                        armz=[d[a] for a in ARMS]
                        meta=json.loads(z.read(group+'_done.json'))
                        assert meta['steps']==600 and meta['arms']==list(ARMS)
                    if fold in index:
                        for obs,ref in zip((p,y,row),index[fold]): np.testing.assert_array_equal(obs,ref)
                    else: index[fold]=(p.copy(),y.copy(),row.copy())
                    audit.append((ds,fold,seed,group+'.npz',hashlib.sha256(blob).hexdigest(),len(row)))
                    arms={}
                    for source in ('mimic','capacity','cross'):
                        target=root/'archives'/'HAR_20261226'/'matched_cnn'/f'{ds}_{source}'/f'test_{tag}.npz'
                        with np.load(target,allow_pickle=False) as f:
                            for k,v in zip(('person','y','row'),(p,y,row)): np.testing.assert_array_equal(v,f[k])
                            for axis in ('s6','sd'):
                                for mode in ('soft','mix','global','cnn'):
                                    for teacher in ('3','6'):
                                        key=axis+'t'+teacher if mode=='soft' else axis+'_'+mode+teacher
                                        if key in f: arms[axis,mode,teacher]=f[key]
                        audit.append((ds,fold,seed,source+'/'+target.name,digest(target),len(row)))
                    assert len(arms)==16
                    for who in np.unique(p):
                        ix=p==who
                        for a,zz in zip(ARMS,armz):
                            raw.append((ds,fold,seed,int(who),a,f1(y[ix],zz[ix])))
                        for mode in ('soft','mix','global','cnn'):
                            ang=f1(y[ix],arms['s6',mode,'6'][ix])-f1(y[ix],arms['s6',mode,'3'][ix])
                            der=f1(y[ix],arms['sd',mode,'6'][ix])-f1(y[ix],arms['sd',mode,'3'][ix])
                            strong.append((ds,fold,seed,int(who),mode,ang,der,ang-der))
            persons=np.concatenate([np.unique(x[0]) for x in index.values()])
            rows=np.concatenate([x[2] for x in index.values()])
            assert np.unique(persons).size==len(persons)==n
            assert np.unique(rows).size==len(rows)==nperswindows
    raw=pd.DataFrame(raw,columns=['dataset','fold','seed','person','arm','F1'])
    strong=pd.DataFrame(strong,columns=['dataset','fold','seed','person','mode','gain_gyro','gain_diff','interaction'])
    audit=pd.DataFrame(audit,columns=['dataset','fold','seed','source','sha256','n_windows'])
    assert len(raw)==2460 and len(strong)==984 and len(audit)==192
    return raw,strong,audit
def crossed(x,folds):
    # Conditional on observed four folds: person resampling in each fixed fold, seeds common globally.
    rng=np.random.default_rng(20261226)
    n,s=x.shape; w=np.zeros((REPS,n))
    for fold in np.unique(folds):
        ix=np.flatnonzero(folds==fold)
        w[:,ix]=rng.multinomial(len(ix),np.ones(len(ix))/len(ix),size=REPS)/n
    seeds=rng.multinomial(s,np.ones(s)/s,size=REPS)/s
    draws=((w@x)*seeds).sum(1)
    ci=np.quantile(draws,[.025,.975])
    lfo=[x[folds!=k].mean() for k in np.unique(folds)]
    lso=[np.delete(x,k,axis=1).mean() for k in range(s)]
    return [x.mean(),*ci,min(lfo),max(lfo),min(lso),max(lso)]
def table(g,col,cat,which):
    return g[g[cat]==which].pivot(index=['fold','person'],columns='seed',values=col).loc[:,list(SEEDS)]
def run():
    root=Path.cwd(); path=Path(sys.argv[1]); out=Path(sys.argv[2]) if len(sys.argv)>2 else ORIGIN/'results'
    if out.exists(): raise SystemExit('Refusing to overwrite existing output: pass a new output directory.')
    raw,st,audit=collect(path,root)
    risk=[]; effect=[]; target=[]; signs=[]; seed_match=[]; matched=[]
    for ds,sub in raw.groupby('dataset'):
        mats={a:table(sub,'F1','arm',a) for a in ARMS}
        base=mats['LS10'].to_numpy(); folds=mats['LS10'].index.get_level_values('fold').to_numpy()
        riskmat={}
        for a,t in mats.items():
            assert t.index.equals(mats['LS10'].index)
            m=t.to_numpy(); d=m-base; allp=m[:,:,None]-base[:,None,:]; mask=~np.eye(len(SEEDS),dtype=bool)
            assert np.isclose(allp[:,mask].mean(),d.mean()) and np.isclose(d.mean(1).mean(),d.mean())
            for name,v in [('paired_run',d),('different_seed',allp[:,mask]),('six_seed_mean',d.mean(1))]:
                v=v.ravel(); risk.append((ds,a,name,len(v),v.mean(),np.mean(v< -1)*100,np.mean(np.abs(v)<=1)*100,np.mean(v>1)*100,np.abs(v).mean(),np.maximum(-v-1,0).mean(),np.maximum(v-1,0).mean()))
            riskmat[a]={'risk_pp':100*(d< -1).astype(float),'shortfall':np.maximum(-1-d,0),'mean':d,
                        'risk_unpaired_pp':100*np.stack([(m[:,k,None]-np.delete(base,k,axis=1)<-1).mean(1) for k in range(len(SEEDS))],axis=1)}
            matched.append((ds,a,*crossed(d,folds)))
        # Negative control is a random unequal-seed pair of two LS10 fits, not a new population.
        for ref in ('KD6','AuxRaw','AuxShuffle','AuxPhysics','Aux3','LS10','DoseKD3','DoseKD6','CE'):
            for measure in ('risk_pp','shortfall','mean','risk_unpaired_pp'):
                x=riskmat['OAID'][measure]-riskmat[ref][measure]
                if measure=='risk_unpaired_pp':
                    # Conditional seed-row sensitivity only; reference-seed column distribution remains fixed. Avoid treating as full CI.
                    continue
                effect.append((ds,ref,measure,*crossed(x,folds)))
    for ds,sub in st.groupby('dataset'):
        mats={a:table(sub,'interaction','mode',a) for a in ('soft','mix','global','cnn')}
        folds=mats['soft'].index.get_level_values('fold').to_numpy()
        for label, v in [('pure',mats['soft']),('half_hard',mats['mix']),('global',mats['global']),('P2',mats['cnn']),
                         ('pure_minus_half_hard',mats['soft']-mats['mix']),('half_hard_minus_global',mats['mix']-mats['global']),
                         ('global_minus_P2',mats['global']-mats['cnn']),('pure_minus_P2',mats['soft']-mats['cnn']),
                         ('half_hard_minus_half_of_pure_descriptive_not_counterfactual',mats['mix']-.5*mats['soft'])]:
            x=v.to_numpy(); target.append((ds,label,*crossed(x,folds),int((x.mean(1)>0).sum()),int((x.mean(0)>0).sum())))
    common=['mean','lo95_fixedfold','hi95_fixedfold','leave_one_fold_min','leave_one_fold_max','leave_one_seed_min','leave_one_seed_max']
    out.mkdir(exist_ok=False)
    def save(name,dat,cols): pd.DataFrame(dat,columns=cols).to_csv(out/name,index=False,float_format='%.9f')
    save('seed_coupling.csv',risk,['dataset','arm_vs_LS10','comparison','dependent_cells_not_n','mean_F1','pct_loss_over1','pct_abs_le1','pct_win_over1','mean_abs_F1','lower_shortfall_F1','upper_excess_F1'])
    save('safety_contrasts.csv',effect,['dataset','ref','OAID_minus_ref',*common])
    save('paired_average.csv',matched,['dataset','arm_vs_LS10',*common])
    save('supervision_contrast.csv',target,['dataset','contrast',*common,'people_positive','seeds_positive'])
    raw.to_csv(out/'person_seed_scores.csv',index=False,float_format='%.10f')
    st.to_csv(out/'person_seed_interactions.csv',index=False,float_format='%.10f')
    audit.to_csv(out/'input_manifest.csv',index=False)
    # Reconcile exact public key contrasts without trusting old scores as input.
    ref_f=pd.read_csv(root/'studies/kd_joint_20261220/journal_20261226/oaid/comparisons.csv')
    print('ref schema',list(ref_f.columns),ref_f.metric.unique())
    for ds in ('UCI','MOT'):
        dd=raw[raw.dataset==ds].groupby('arm').F1.mean()
        old=ref_f[(ref_f.ds==ds)&(ref_f.phase=='all')&(ref_f.metric=='F1')]
        if len(old)==0: old=ref_f[(ref_f.ds==ds)&(ref_f.phase=='all')&(ref_f.metric=='overall')]
        if len(old)==0: old=ref_f[(ref_f.ds==ds)&(ref_f.phase=='all')&(ref_f.metric=='macro')]
        assert len(old)==9, (ds,ref_f.metric.unique())
        for row in old.itertuples(): assert abs(dd['OAID']-dd[row.baseline]-row.delta)<1e-7
    print('verified',len(raw),'person-seed-arm scores,',len(st),'person-seed-mode interactions,',len(audit),'inputs; stored',out)
if __name__=='__main__': run()
