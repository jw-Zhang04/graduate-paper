#!/usr/bin/env python3
"""Compute predeclared paired direction-average estimands, no model selection."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
import hashlib,json,itertools
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;OUT=HERE/'outputs'
SEEDS=(9101,9102,9103,9201,9202,9203)
ARMS=('CE','LS10','KD6','DoseKD3','DoseKD6','AuxRaw','OAID','AuxShuffle','AuxPhysics','Aux3')
CANDS=('OAID','AuxPhysics')
STATES=[(0,'none',0)]+[(angle,axis,direction) for angle in (20,35) for axis in 'xyz' for direction in (-1,1)]
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def load(ds):
    verified=json.loads((OUT/'rotated_verified.json').read_text('utf-8'))
    assert len(verified['entries'])==48
    hashes={(a['ds'],a['fold'],a['seed']):a['npz_sha256'] for a in verified['entries']}
    tp={}
    result=[]
    reference={}
    for h in range(4):
        for s in SEEDS:
            path=OUT/'rotated'/f'{ds}_h{h}_s{s}.npz'
            assert sha(path)==hashes[ds,h,s]
            with np.load(path,allow_pickle=False) as q:
                p,y,row,fold,pp=[q[k] for k in ('person','y','row','fold','pred')]
                assert q['arms'].tolist()==list(ARMS) and list(zip(q['angle'],q['axis'],q['sign']))==STATES
                assert np.all(fold==h) and pp.shape==(10,13,len(p)) and (pp<6).all()
                if h not in reference:reference[h]=(p.copy(),y.copy(),row.copy())
                np.testing.assert_array_equal(p,reference[h][0]);np.testing.assert_array_equal(y,reference[h][1]);np.testing.assert_array_equal(row,reference[h][2])
                with np.load(OUT/'clean'/f'{ds}_h{h}_s{s}.npz',allow_pickle=False) as clean:
                    np.testing.assert_array_equal(pp[:,0],clean['pred'])
                for who in np.unique(p):
                    use=p==who;labels=y[use];assert set(labels)==set(range(6))
                    for i,arm in enumerate(ARMS):
                        pred0=pp[i,0,use]
                        for j,(angle,axis,sgn) in enumerate(STATES):
                            pred=pp[i,j,use]
                            cm=np.bincount(6*labels+pred,minlength=36).reshape(6,6)
                            f1=200*np.diag(cm)/(cm.sum(0)+cm.sum(1))
                            if ds=='UCI':dynamic=3
                            else:dynamic=4
                            item=dict(ds=ds,person=int(who),fold=h,seed=s,arm=arm,angle=angle,axis=axis,sign=sgn,windows=len(labels),
                                macro=f1.mean(),dynamic=f1[:dynamic].mean(),static=f1[dynamic:].mean(),acc=100*np.trace(cm)/cm.sum(),flip=100*np.mean(pred!=pred0))
                            item.update({f'F1_class{i}':v for i,v in enumerate(f1)})
                            result.append(item)
                            tp[who,s,arm,j]=cm
    d=pd.DataFrame(result);assert len(d)==(17 if ds=='UCI' else 24)*6*10*13
    assert d.groupby('person').fold.nunique().max()==1
    return d,tp
def bootstrap(p,s,seed=20261226):
    rng=np.random.default_rng([seed,p,s]);n=20000
    wp=rng.multinomial(p,np.full(p,1/p),size=n)/p
    ws=rng.multinomial(s,np.full(s,1/s),size=n)/s
    return wp,ws
def stats(x,b):
    wp,ws=b
    assert x.shape==(wp.shape[1],ws.shape[1])
    cross=np.einsum('bi,ij,bj->b',wp,x,ws,optimize=True)
    fixed=wp@x.mean(1)
    q=np.quantile(cross,[.00625,.025,.975,.99375]);f=np.quantile(fixed,[.025,.975])
    return dict(mean=x.mean(),lo98_75=q[0],lo95=q[1],hi95=q[2],hi98_75=q[3],lo_people95=f[0],hi_people95=f[1],people_positive=int((x.mean(1)>0).sum()),people_total=x.shape[0],seeds_positive=int((x.mean(0)>0).sum()))
def matrix(d,metric,arm,angle):
    r=d[(d.arm==arm)&(d.angle==angle)]
    df=r.groupby(['person','seed'],sort=True)[metric].mean().unstack('seed')
    assert list(df.columns)==list(SEEDS) and df.notna().all().all()
    return df.to_numpy()
def append_stats(out,base,x,b,metric):
    out.append(dict(**base,estimand=metric,**stats(x,b)))
def analyse(ds,d):
    people=np.sort(d.person.unique());n=len(people);b=bootstrap(n,len(SEEDS));all_rows=[];details=[];seeds=[];perfold=[];directions=[];diagnostic=[]
    for metric in ('macro','dynamic','static','acc'):
        data={(a,k):matrix(d,metric,a,k) for a in ARMS for k in (0,20,35)}
        for angle in (20,35):
            for arm in ARMS:
                ctrls=('LS10',) if arm not in CANDS else tuple(c for c in ARMS if c!=arm)
                for ctrl in ctrls:
                    xc=data[arm,0]-data[ctrl,0]
                    xa=data[arm,angle]-data[ctrl,angle]
                    xd=xa-xc
                    base=dict(ds=ds,angle=angle,arm=arm,control=ctrl,metric=metric)
                    append_stats(details,base,xc,b,'clean_difference')
                    append_stats(details,base,xa,b,'rotated_difference')
                    append_stats(details,base,xd,b,'degradation_difference')
                    if metric=='macro':
                        for i,s in enumerate(SEEDS):
                            seeds.append(dict(**base,seed=s,clean_difference=xc[:,i].mean(),rotated_difference=xa[:,i].mean(),degradation_difference=xd[:,i].mean()))
                        pp=d[['person','fold']].drop_duplicates().sort_values('person');assert np.array_equal(pp.person,people)
                        for h in range(4):
                            m=pp.fold.to_numpy()==h
                            perfold.append(dict(**base,fold=h,clean_difference=xc[m].mean(),rotated_difference=xa[m].mean(),degradation_difference=xd[m].mean()))
            ctrl='LS10'
            for a in ARMS:
                clean=data[a,0];rot=data[a,angle];control0=data[ctrl,0];controlr=data[ctrl,angle]
                rc=stats(clean-control0,b);rr=stats(rot-controlr,b);rd=stats((rot-clean)-(controlr-control0),b)
                rec=dict(ds=ds,metric=metric,angle=angle,arm=a,clean=clean.mean(),rotated=rot.mean(),drop=(clean-rot).mean())
                for k,v in [('clean_vs_LS',rc),('rotated_vs_LS',rr),('robust_vs_LS',rd)]:rec.update({k+'_'+t:val for t,val in v.items()})
                all_rows.append(rec)
    for (a,angle,axis,sign),g in d.groupby(['arm','angle','axis','sign'],sort=False):
        q=d[(d.arm=='LS10')&(d.angle==angle)&(d.axis==axis)&(d.sign==sign)].sort_values(['person','seed'])
        base=d[(d.arm==a)&(d.angle==0)].sort_values(['person','seed']);c0=d[(d.arm=='LS10')&(d.angle==0)].sort_values(['person','seed'])
        g=g.sort_values(['person','seed']);assert np.array_equal(g[['person','seed']],q[['person','seed']]) and np.array_equal(g[['person','seed']],base[['person','seed']])
        for metric in ('macro','dynamic','static','acc'):
            xa=g[metric].to_numpy().reshape(n,-1);xb=q[metric].to_numpy().reshape(n,-1)
            ca=base[metric].to_numpy().reshape(n,-1);cb=c0[metric].to_numpy().reshape(n,-1)
            v=stats((xa-ca)-(xb-cb),b)
            directions.append(dict(ds=ds,arm=a,angle=angle,axis=axis,sign=sign,metric=metric,mean=xa.mean(),clean=ca.mean(),drop=(ca-xa).mean(),flip=g.flip.mean(),**{'robust_vs_LS_'+k:val for k,val in v.items()}))
    for angle in (20,35):
        for arm in ARMS:
            g=d[(d.arm==arm)&(d.angle==angle)]
            worst=g.groupby(['axis','sign']).macro.mean().min()
            flip=g.groupby(['person','seed']).flip.mean().mean()
            g0=d[(d.arm==arm)&(d.angle==0)]
            diagnostic.append(dict(ds=ds,arm=arm,angle=angle,worst_direction_mean=worst,flip=flip,clean=g0.macro.mean(),mean_rotated=g.macro.mean()))
    return map(pd.DataFrame,(all_rows,details,seeds,perfold,directions,diagnostic))
def gate(summary,details):
    result=[]
    for a in CANDS:
        def row(ds):return summary[(summary.ds==ds)&(summary.arm==a)&(summary.angle==20)&(summary.metric=='macro')].iloc[0]
        clean=all(row(ds).clean_vs_LS_lo98_75>-1 for ds in ('UCI','MOT'))
        improves=[];controlpass=[]
        for ds,other in (('UCI','MOT'),('MOT','UCI')):
            r=row(ds);o=row(other)
            success=bool(r.robust_vs_LS_mean>=1 and r.robust_vs_LS_lo98_75>0 and r.rotated_vs_LS_lo98_75>0
                         and o.robust_vs_LS_lo98_75>-1 and o.rotated_vs_LS_lo98_75>-1)
            improves.append(ds if success else '')
            if a=='OAID':
                sel=details[(details.ds==ds)&(details.arm==a)&(details.control.isin(['AuxRaw','AuxShuffle','AuxPhysics']))&
                            (details.angle==20)&(details.metric=='macro')&(details.estimand.isin(['degradation_difference','rotated_difference']))]
                assert len(sel)==6
                passed=bool((sel.lo98_75>0).all())
            else:passed=True
            controlpass.append(ds if passed else '')
        qualified=[ds for ds in improves if ds and ds in controlpass]
        result.append(dict(arm=a,clean_noninferiority=bool(clean),datasets_passing_LS_robust_and_other_NI=[x for x in improves if x],
                           datasets_passing_aux_controls=[x for x in controlpass if x],qualified=bool(clean and qualified),qualifying_datasets=qualified if clean else []))
    return result
def main():
    frames=[];results=[];conf=[]
    for ds in ('UCI','MOT'):
        d,cms=load(ds);frames.append(d);results.append(list(analyse(ds,d)))
        # Every person x seed x model x condition raw confusion is stored compactly.
        for (person,seed,arm,j),c in sorted(cms.items()):
            angle,axis,sgn=STATES[j]
            conf.append(dict(ds=ds,person=person,seed=seed,arm=arm,angle=angle,axis=axis,sign=sgn,**{f'c{i}{k}':int(c[i,k]) for i in range(6) for k in range(6)}))
    d=pd.concat(frames,ignore_index=True);d.to_csv(OUT/'person_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(conf).to_csv(OUT/'confusion.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    names=('summary','comparisons','seed_differences','fold_differences','directions','diagnostics')
    final=[]
    for i,name in enumerate(names):
        df=pd.concat([r[i] for r in results],ignore_index=True)
        df.to_csv(OUT/(name+'.csv'),index=False);final.append(df)
    decision=gate(final[0],final[1])
    (OUT/'decision.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
    print(json.dumps(decision,indent=2))
    sel=final[0][(final[0].metric=='macro')&(final[0].arm.isin(['LS10','OAID','AuxPhysics','AuxRaw','AuxShuffle','KD6']))]
    print(sel[['ds','angle','arm','clean','rotated','drop','robust_vs_LS_mean','robust_vs_LS_lo98_75','robust_vs_LS_hi98_75','rotated_vs_LS_mean','rotated_vs_LS_lo98_75','rotated_vs_LS_hi98_75']].round(3).to_string(index=False))
if __name__=='__main__':main()

